import json

import numpy as np
import pytest

from conftest import LAYER, PREDICT, layer_cfg, run_steps
from srme.qc import metrics as mt
from srme.qc import mute
from srme.stages import adapt, qc
from srme.stages.common import qc_mute_curve
from srme.store import StageReader

CURVE = mute.DEFAULT_CURVE
DT = 0.004


# ---------------------------------------------------------------- mute
def test_mute_times_match_curve():
    offs = np.array([p[0] for p in CURVE], float)
    assert np.allclose(mute.mute_times(offs, CURVE), [p[1] for p in CURVE])
    # linear between nodes, flat beyond the ends
    assert mute.mute_times([325.0], CURVE)[0] == pytest.approx((1.147 + 1.188) / 2)
    assert mute.mute_times([100.0, 3500.0], CURVE).tolist() == [1.147, 2.175]


@pytest.mark.parametrize("side", ["after", "before", "centered"])
def test_mute_weights(side):
    offs = np.array([p[0] for p in CURVE], float)
    nt, taper = 876, 0.08
    w = mute.weights(offs, nt, DT, CURVE, taper, side)
    t = DT * np.arange(nt)
    shift = {"after": 0.0, "before": -taper, "centered": -taper / 2}[side]
    for i, (_, tm) in enumerate(CURVE):
        start = tm + shift
        assert np.all(w[i, t <= start + 1e-9] == 0)
        assert np.all(w[i, t >= start + taper - 1e-9] == 1)
        ramp = (t > start + 1e-9) & (t < start + taper - 1e-9)
        assert np.all((w[i, ramp] > 0) & (w[i, ramp] < 1))
        assert np.all(np.diff(w[i]) >= -1e-15)                    # monotone
    if side == "after":
        # nothing above the curve survives: the reference's early model error is excluded
        assert np.all(w[0, t <= 1.147] == 0)


# ---------------------------------------------------------------- metrics
def test_metric_functions_known_answers(rng):
    a = rng.standard_normal(1000)
    b = rng.standard_normal(1000)
    b -= (a @ b) / (a @ a) * a                                       # orthogonal to a
    assert mt.corr(a @ (2 * a), a @ a, 4 * a @ a) == pytest.approx(1.0)
    assert mt.corr(-(a @ a), a @ a, a @ a) == pytest.approx(-1.0)
    assert mt.corr(a @ b, a @ a, b @ b) == pytest.approx(0.0, abs=1e-12)
    assert mt.energy_ratio(4 * a @ a, a @ a) == pytest.approx(4.0)
    assert mt.rms_ratio(0.01 * (a @ a), a @ a) == pytest.approx(0.1)
    assert np.isnan(mt.corr(1.0, 0.0, 1.0)) and np.isnan(mt.rms_ratio(1.0, 0.0))


def test_gather_sums_and_summarize(rng):
    nchan, nt = 12, 300
    gh = rng.standard_normal((nchan, nt))
    mult = rng.standard_normal((nchan, nt))
    demult = gh + 0.1 * mult                         # 10 % residual multiples
    offs = 150 + 25 * np.arange(nchan)
    tmask = mt.window_masks(nt, DT, [[0, 0.6], [0.6, 2.0]])
    bmask = mt.band_masks(offs, [[0, 300], [300, 1000]])
    s = mt.gather_sums(gh, mult, tmask, bmask)
    i = (offs >= 300) & (offs <= 1000)
    assert s[1, 1] == pytest.approx(np.sum(gh[i][:, 150:] * mult[i][:, 150:]))
    sums = lambda a, b: mt.gather_sums(a, b, tmask, bmask)
    S = {"e_mult": sums(mult, mult), "e_gh": sums(gh, gh), "e_demult": sums(demult, demult),
         "e_demult_minus_gh": sums(demult - gh, demult - gh), "x_demult_gh": sums(demult, gh),
         "e_fs": sums(gh + mult, gh + mult), "e_fs_minus_gh": sums(mult, mult),
         "e_matched": sums(0.5 * mult, 0.5 * mult), "x_matched_mult": sums(0.5 * mult, mult)}
    m = mt.summarize(S)
    assert np.allclose(m["demult"]["residual_multiples"], 0.1)
    assert np.allclose(m["input"]["residual_multiples"], 1.0)
    assert np.allclose(m["matched_fidelity"]["corr_with_mult"], 1.0)
    assert np.all(np.asarray(m["demult"]["corr_with_gh"]) > 0.99)


def test_regions_split():
    r = qc.regions(100, 20)
    assert len(r["left_edge"]) == 20 and len(r["right_edge"]) == 20
    assert len(r["centre"]) == 60 and r["centre"][0] == 20
    assert set(qc.regions(30, 20)) == {"all"}


# ---------------------------------------------------------------- stage
@pytest.fixture(scope="module")
def full_run(tmp_path_factory, layer_survey):
    root = tmp_path_factory.mktemp("qcrun")
    cfg = layer_cfg(root, layer_survey,
                    qc={"channels_to_plot": [1, 20],
                        "windows": [[1.1, 1.6], [1.6, 2.0]],
                        "focus": [{"name": "second_order", "channels": [1], "tmin": 1.75,
                                   "tmax": 1.85, "plot_tmin": 1.5, "plot_tmax": 2.0}]})
    run_steps(cfg, PREDICT + " adapt")
    return cfg


def test_qc_stage_metrics_and_figures(full_run):
    cfg = full_run
    qc.run(cfg)
    r = StageReader(cfg, "qc")
    m = r.json("metrics.json")
    assert m["windows"] == ["1.1-1.6s", "1.6-2s", "all"]
    # automatic edge width: ceil(max offset 1025 m / (2 * 25 m)) = 21 shots
    assert m["edge_shots"] == 21
    assert set(m["regions"]) == {"all", "centre", "left_edge", "right_edge"}
    c = m["regions"]["centre"]
    # input residual is exactly the multiples; adapt reduces it a lot
    assert c["input"]["residual_multiples"][-1][-1] == pytest.approx(1.0, rel=1e-4)
    res = c["adapt"]["residual_multiples"][-1][-1]
    assert res < 0.15, res
    assert c["adapt"]["matched_fidelity"][-1][-1] > 0.95
    assert c["adapt"]["pred_fidelity"][-1][-1] > 0.9
    # cable-side line start: bounce points before the first shot -> much worse
    assert m["regions"]["left_edge"]["adapt"]["residual_multiples"][-1][-1] > 3 * res
    assert len(m["per_shot"]["shot_x"]) == LAYER["nshot"]
    assert "second_order" in m["focus"]
    figs = {p.name for p in (r.path / "figures").iterdir()}
    assert {"offset_ch001.png", "offset_ch020.png", "spectra.png", "residual_per_shot.png",
            "focus_second_order.png"} <= figs
    assert sum(n.startswith("shot_fldr") for n in figs) >= 2
    assert "residual mult." in (r.path / "qc_summary.md").read_text()


def test_qc_metrics_match_direct_computation(full_run):
    """Region metric = direct computation on muted cubes (independent of the sums)."""
    cfg = full_run
    qc.run(cfg, force=True)
    m = StageReader(cfg, "qc").json("metrics.json")
    ri, ra = StageReader(cfg, "ingest"), StageReader(cfg, "adapt")
    from srme.geometry import Geometry
    g = json.loads((ri.path / "geometry.json").read_text())
    W = mute.weights(g["offsets"], g["ns"], g["dt"], qc_mute_curve(cfg, Geometry.from_dict(g)))
    gh, mult = np.asarray(ri.array("gh")) * W, np.asarray(ri.array("mult")) * W
    dm = np.asarray(ra.array("demult")) * W
    direct = np.linalg.norm(dm - gh) / np.linalg.norm(mult)
    assert m["regions"]["all"]["adapt"]["residual_multiples"][-1][-1] == pytest.approx(direct, rel=1e-6)


def test_qc_on_predict_only(tmp_path, layer_survey):
    """Usable on any stage output: a prediction step alone gives fidelity only."""
    cfg = layer_cfg(tmp_path / "runs", layer_survey, qc={"figures": True, "compare": ["predict"]})
    run_steps(cfg, PREDICT + " qc")
    m = StageReader(cfg, "qc").json("metrics.json")
    assert "residual_multiples" not in m["regions"]["all"]["predict"]
    assert m["regions"]["centre"]["predict"]["pred_fidelity"][-1][-1] > 0.9


def test_qc_compares_variants(full_run):
    cfg = full_run
    adapt.run(cmod := cfgmod_merge(cfg, {"adapt": {"chain": [{"params": {"win_x": 12}}]}}), variant="narrow")
    c = cfgmod_merge(cfg, {"qc": {"compare": ["adapt", "adapt@narrow"], "figures": True}})
    qc.run(c, variant="cmp")
    r = StageReader(c, "qc@cmp")
    m = r.json("metrics.json")
    assert m["candidates"] == ["adapt", "adapt@narrow"]
    for lab in ("adapt", "adapt@narrow"):
        assert m["regions"]["centre"][lab]["residual_multiples"][-1][-1] < 0.2
    text = (r.path / "qc_summary.md").read_text()
    assert "adapt@narrow" in text
    assert (r.path / "figures" / "residual_per_shot.png").exists()


def test_qc_default_windows_bands_channels(full_run):
    from srme.geometry import Geometry
    g = Geometry.from_dict(StageReader(full_run, "ingest").json("geometry.json"))
    curve = qc_mute_curve(full_run, g)
    assert curve is not None and curve[0][1] == pytest.approx(4 * 450 / 1500 - 0.05)
    w = qc.auto_windows(g, curve)
    assert len(w) == 3 and w[0][0] == pytest.approx(curve[0][1], abs=1e-3)
    assert w[-1][1] == pytest.approx(g.ns * g.dt, abs=1e-3)
    assert qc.auto_bands(g)[-1][1] == pytest.approx(g.offsets[-1])
    assert qc.auto_channels(114) == [1, 10, 60, 110]


def cfgmod_merge(cfg, over):
    from srme import config as cfgmod
    return cfgmod.from_dict(cfgmod.deep_merge(cfg.to_dict(), over))


def test_qc_per_step_of_adapt_chain(full_run):
    """Every step of a chain is a QC candidate; incremental metrics, one table row per
    step, step-by-step figures; single-step chains add nothing."""
    cfg = cfgmod_merge(full_run, {"adapt": {"chain": [
        {"step": "l2_global", "params": {"filter_len": 0.04}},
        {"step": "l2_local", "name": "local", "params": {"win_x": 16}},
        {"step": "wavelet_unary_wiener", "params": {"n_traces": 7}}]}})
    adapt.run(cfg, variant="chain3")
    c = cfgmod_merge(cfg, {"qc": {"compare": ["adapt", "adapt@chain3"], "channels_to_plot": [1],
                                  "focus": []}})
    qc.run(c, variant="steps")
    r = StageReader(c, "qc@steps")
    m = r.json("metrics.json")
    steps = ["adapt@chain3/00_l2_global", "adapt@chain3/01_l2_local",
             "adapt@chain3/02_wavelet_unary_wiener"]
    assert m["candidates"] == ["adapt", "adapt@chain3"] + steps
    rows = m["chains"]["adapt@chain3"]["rows"]
    assert set(m["chains"]) == {"adapt@chain3"}
    assert [x["index"] for x in rows] == [0, 1, 2]
    assert [x["name"] for x in rows] == ["l2_global", "local", "wavelet_unary_wiener"]
    cen = m["regions"]["centre"]
    assert rows[0]["delta_residual_multiples"] == pytest.approx(
        rows[0]["residual_multiples"] - cen["input"]["residual_multiples"][-1][-1])
    for a, b in zip(rows, rows[1:]):
        assert b["delta_residual_multiples"] == pytest.approx(b["residual_multiples"] - a["residual_multiples"])
        assert b["delta_corr_with_gh"] == pytest.approx(b["corr_with_gh"] - a["corr_with_gh"])
    for x in rows:
        print(f"step {x['index']} {x['name']}: residual {x['residual_multiples']:.3f} "
              f"(delta {x['delta_residual_multiples']:+.3f}), corr gh {x['corr_with_gh']:.3f}, "
              f"removed corr gh {x['removed_corr_with_gh']:+.3f}")
    assert rows[0]["residual_multiples"] < 0.5 and rows[0]["delta_residual_multiples"] < -0.5
    # last step = the stage's final result (float32 vs float64 subtraction only)
    assert rows[-1]["residual_multiples"] == pytest.approx(
        cen["adapt@chain3"]["residual_multiples"][-1][-1], rel=1e-4)
    # what step 1 removed, checked against a direct computation (all shots)
    ri, ra = StageReader(c, "ingest"), StageReader(c, "adapt@chain3")
    from srme.geometry import Geometry
    g = Geometry.from_dict(ri.json("geometry.json"))
    W = mute.weights(g.offsets, g.ns, g.dt, qc_mute_curve(c, g))
    rem = (np.asarray(ra.array("01_l2_local/matched"), float)
           - np.asarray(ra.array("00_l2_global/matched"), float)) * W
    gh, mult = np.asarray(ri.array("gh")) * W, np.asarray(ri.array("mult")) * W
    s1 = m["regions"]["all"][steps[1]]
    assert s1["removed_energy_vs_mult"][-1][-1] == pytest.approx(np.sum(rem ** 2) / np.sum(mult ** 2), rel=1e-6)
    assert s1["removed_corr_with_gh"][-1][-1] == pytest.approx(
        np.sum(rem * gh) / np.sqrt(np.sum(rem ** 2) * np.sum(gh ** 2)), rel=1e-6, abs=1e-9)
    text = (r.path / "qc_summary.md").read_text()
    assert "## Adapt chain adapt@chain3" in text
    chain_part = text.split("## Adapt chain adapt@chain3")[1].split("\n## ")[0]
    assert sum(line.startswith(("| 0 | l2_global", "| 1 | l2_local", "| 2 | wavelet"))
               for line in chain_part.splitlines()) == 3
    assert "## Do-no-harm gate: adapt@chain3" in text
    assert "| centre | adapt@chain3/" not in text            # main tables: final results only
    figs = {p.name for p in (r.path / "figures").iterdir()}
    assert "chain_adapt_chain3_offset_ch001.png" in figs
    assert any(f.startswith("chain_adapt_chain3_shot_fldr") for f in figs)
    assert not any(f.startswith("chain_adapt_") and "chain3" not in f for f in figs)
    # switched off
    qc.run(cfgmod_merge(c, {"qc": {"per_step": False, "figures": False}}), variant="nosteps")
    assert StageReader(c, "qc@nosteps").json("metrics.json")["candidates"] == ["adapt", "adapt@chain3"]


def _paired_S(rng, n=60):
    """Per-shot sums [n, 1, 1] for a baseline 'a', an identical 'b', a uniformly better 'c'
    and a noisy 'd' with no systematic difference."""
    e_mult = rng.uniform(1.0, 2.0, n)
    e_gh = rng.uniform(1.0, 2.0, n)
    base = 0.2 * e_mult
    S = {"e_mult": e_mult, "e_gh": e_gh,
         "e_a_minus_gh": base, "e_b_minus_gh": base.copy(), "e_c_minus_gh": 0.8 * base,
         "e_d_minus_gh": base * rng.uniform(0.5, 1.5, n),
         "e_a": 0.9 * e_gh, "e_b": 0.9 * e_gh, "e_c": 0.9 * e_gh, "e_d": 0.9 * e_gh}
    return {k: v[:, None, None] for k, v in S.items()}


def test_paired_bootstrap_statistics(rng):
    S = _paired_S(rng)
    out = qc.paired_stats(S, ["a", "b", "c", "d"], np.arange(60), "a", n_boot=500, block=10, seed=1)
    rows = {r["candidate"]: r for r in out["rows"]}
    assert rows["b"]["d_residual"] == 0 and rows["b"]["ci_residual"] == [0.0, 0.0]
    assert not rows["b"]["sig_residual"]
    assert rows["c"]["d_residual"] < 0 and rows["c"]["sig_residual"] and rows["c"]["shots_better"] == 1.0
    assert rows["d"]["ci_residual"][0] < rows["d"]["d_residual"] < rows["d"]["ci_residual"][1]
    assert not rows["c"]["sig_E_ratio"]
    again = qc.paired_stats(S, ["a", "b", "c", "d"], np.arange(60), "a", n_boot=500, block=10, seed=1)
    assert again == out                                        # deterministic


def test_paired_section_in_qc_report(full_run):
    cfg = cfgmod_merge(full_run, {"adapt": {"chain": [{"params": {"win_x": 12}}]}})
    adapt.run(cfg, variant="paired_narrow")
    c = cfgmod_merge(cfg, {"qc": {"compare": ["adapt", "adapt@paired_narrow"], "figures": False,
                                  "paired": {"n_boot": 200}}})
    qc.run(c, variant="paired")
    r = StageReader(c, "qc@paired")
    m = r.json("metrics.json")
    p = m["paired"]
    assert p["baseline"] == "adapt" and [x["candidate"] for x in p["rows"]] == ["adapt@paired_narrow"]
    row = p["rows"][0]
    assert row["ci_residual"][0] <= row["d_residual"] <= row["ci_residual"][1]
    assert "## Paired comparison with adapt" in (r.path / "qc_summary.md").read_text()


def test_error_qc_in_report_and_figures(full_run):
    cfg = cfgmod_merge(full_run, {"adapt": {"chain": [{"params": {"win_x": 12}}]}})
    adapt.run(cfg, variant="err_narrow")
    c = cfgmod_merge(cfg, {"qc": {"compare": ["adapt", "adapt@err_narrow"], "figures": True,
                                  "per_step": False, "gate": {"enabled": False},
                                  "paired": {"n_boot": 200}, "errors": {"channels": [1, 20]}}})
    qc.run(c, variant="errors")
    r = StageReader(c, "qc@errors")
    e = r.json("metrics.json")["errors"]
    assert e["runs"] == ["adapt", "adapt@err_narrow"] and e["models"][-1] == "raw:predict"
    allr = e["regions"]["all"]["adapt"]
    # the error ratio over all bins equals the QC residual (fs = gh + mult exactly)
    res = r.json("metrics.json")["regions"]["all"]["adapt"]["residual_multiples"][-1][-1]
    assert allr["error_ratio"][-1][-1] == pytest.approx(res, rel=1e-6)
    assert np.asarray(allr["leak_corr"]).shape == (len(e["time_bins"]) + 1, len(e["offset_bins"]) + 1)
    assert e["paired"]["baseline"] == "adapt" and "pair_map" in e
    figs = {p.name for p in (r.path / "figures").iterdir()}
    assert {"errors_offset_ch001.png", "errors_offset_ch020.png"} <= figs
    assert any(f.startswith("errors_shot_fldr") for f in figs)
    assert any(f.startswith("errors_maps_") for f in figs) and any(f.startswith("errors_curves_") for f in figs)
    assert "## Model error E = M_matched" in (r.path / "qc_summary.md").read_text()
