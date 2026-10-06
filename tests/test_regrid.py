import numpy as np
import pytest

from conftest import LAYER, layer_cfg, run_steps
from srme import config as cfgmod
from srme.precond import regrid
from srme.store import StageReader
from srme.wavelet import ricker

DT = 0.004
EVENTS = [(0.6, 1500, 1.0), (1.05, 1800, 0.6), (1.2, 1500, -0.8), (1.6, 2200, 0.5),
          (1.8, 1500, 0.6)]


def gather(h, nt, events=EVENTS, f0=25.0):
    t = DT * np.arange(nt)
    d = np.zeros((len(h), nt))
    for t0, v, a in events:
        d += a * ricker(t[None, :] - np.sqrt(t0**2 + (np.asarray(h)[:, None] / v) ** 2), f0)
    return d


def test_window_bumps_partition_of_unity():
    h = np.linspace(0, 3000, 301)
    s = sum(regrid.bump(h, c, 700.0) for c in regrid.centres(3000, 700.0))
    assert np.allclose(s, 1.0)


def test_interp_gather_accuracy_near_and_far():
    """50 m -> 25 m in a CMP gather, incl. a head-wave-like event arriving before
    h/1500 at far offsets (which NMO with the water velocity cannot represent)."""
    nt = 876
    h = 25.0 * np.arange(120)
    t = DT * np.arange(nt)
    truth = gather(h, nt, EVENTS + [(2.6, 3200, 0.4)])
    truth += 0.5 * ricker(t[None, :] - (h[:, None] / 2200 + 0.44), 25.0) * (h[:, None] > 840)
    have = np.arange(120) % 2 == 0
    pred, ok = regrid.interp_gather(truth[have], h[have], h[~have], DT, regrid.Params(), {})
    assert ok.all()
    near = h[~have] < 800
    e_near = regrid._band_errors(pred[near], truth[~have][near], DT)
    e_far = regrid._band_errors(pred[~near], truth[~have][~near], DT)
    assert max(e_near) < 0.08, e_near            # observed ~0.04-0.06
    assert e_far[0] < 0.15 and e_far[2] < 0.3, e_far   # observed ~0.09 / 0.21


def test_regrid_1d_survey_exactness_and_accuracy():
    """1D earth: the fine-grid truth is known everywhere."""
    nshot, nfull, nt = 16, 32, 400
    hf = 12.5 * np.arange(2 * nfull - 1)
    truth_f = gather(hf, nt)
    full = np.broadcast_to(truth_f[0::2], (nshot, nfull, nt)).astype(np.float32).copy()
    flags = np.ones((nshot, nfull), np.int8)
    flags[:, :2] = 2                                # near offsets "reconstructed"
    fine, ff, st = regrid.regrid(full, flags, 25.0, DT, regrid.Params(holdout_every=4))
    assert fine.shape == (2 * nshot - 1, 2 * nfull - 1, nt)
    assert np.array_equal(fine[0::2, 0::2], full)            # originals untouched
    assert np.array_equal(ff[0::2, 0::2], flags)
    ref = np.broadcast_to(truth_f, fine.shape)
    inner = slice(8, 2 * nshot - 9)
    for code, lim in ((regrid.INTERP_OFFSET, 0.08), (regrid.INTERP_MIDPOINT, 0.08)):
        m = ff[inner] == code
        assert m.sum() > 50
        err = regrid._band_errors(fine[inner][m], ref[inner][m], DT)
        assert max(err) < lim, (code, err)          # observed: offset <= 0.056, midpoint <= 0.02
    assert st["holdout_offset"]["n"] > 0 and st["holdout_midpoint"]["n"] > 0


def test_regrid_parallel_identical():
    nshot, nfull, nt = 6, 12, 200
    full = np.broadcast_to(gather(25.0 * np.arange(nfull), nt), (nshot, nfull, nt)).astype(np.float32)
    flags = np.ones((nshot, nfull), np.int8)
    p = regrid.Params(holdout_every=0)
    a, fa, _ = regrid.regrid(full, flags, 25.0, DT, p)
    b, fb, _ = regrid.regrid(full, flags, 25.0, DT, p, workers=2)
    assert np.allclose(a, b, atol=1e-6) and np.array_equal(fa, fb)


def test_iterative_with_regrid_rejected():
    with pytest.raises(cfgmod.ConfigError, match="iterative"):
        cfgmod.from_dict({"datamatrix": {"input": "regrid"}, "predict": {"iterations": 2}})


def test_regrid_stage_end_to_end(tmp_path, layer_survey):
    """regrid step on the analytic layer: data matrix on 12.5 m, prediction output on the
    original 25 m traces, at least as good as the acquisition grid."""
    def run(fine, root):
        cfg = layer_cfg(root, layer_survey,
                        regrid={"holdout_every": 20, "write_su": fine},
                        datamatrix={"input": "regrid" if fine else "nearoffset"})
        steps = "ingest direct nearoffset" + (" regrid" if fine else "") + \
                " datamatrix operator predict"
        run_steps(cfg, steps)
        return cfg

    c1, c2 = run(False, tmp_path / "r1"), run(True, tmp_path / "r2")
    rr = StageReader(c2, "regrid")
    d2 = StageReader(c2, "datamatrix").json("datamatrix.json")
    n, ch = LAYER["nshot"], LAYER["nchan"]
    assert d2["dx"] == 12.5 and d2["offset_step"] == 2
    assert len(d2["shot_grid"]) == 2 * n - 1
    fine = rr.array("gathers")
    coarse = StageReader(c2, "nearoffset").array("gathers")
    assert np.array_equal(fine[0::2, 0::2], coarse)
    assert (rr.path / "gathers.su").exists()
    assert rr.json("regrid_qc.json")["holdout_offset"]["n"] > 0
    mult = np.asarray(StageReader(c1, "ingest").array("mult"))
    sl = (slice(n // 2 - 4, n // 2 + 4), slice(None), slice(int(1.1 / DT), None))

    def corr(cfg):
        p = np.asarray(StageReader(cfg, "predict").array("pred"))
        assert p.shape == (n, ch, LAYER["ns"])
        a, b = p[sl].ravel().astype(float), mult[sl].ravel().astype(float)
        return float(a @ b / np.sqrt((a @ a) * (b @ b)))

    # MCG on the regridded matrix: selected acquisition traces map to the fine grid
    from srme.stages import predict
    cm = layer_cfg(tmp_path / "r2", layer_survey, regrid={"holdout_every": 20},
                   datamatrix={"input": "regrid"},
                   predict={"mcg": [{"fldr": n // 2, "channel": 5}]})
    predict.run(cm, variant="mcg")
    info = StageReader(cm, "predict@mcg").json("mcg.json")
    assert info["dx"] == 12.5 and info["traces"][0]["stack_vs_pred_rel"] < 1e-4

    c_1, c_2 = corr(c1), corr(c2)
    print(f"layer corr(pred, mult): acquisition grid {c_1:.4f}, regrid {c_2:.4f}")
    assert c_2 > 0.93 and c_2 >= c_1 - 0.01


def test_gathers_su_headers_exact_half_metres(tmp_path):
    from srme.io import su
    from srme.stages.regrid import write_gathers_su
    cube = np.zeros((3, 4, 10), np.float32)
    grid = {"grid_origin": 1000.0, "dx": 12.5, "shot_grid": [10, 11, 12], "cable_side": -1,
            "dt": 0.004}
    write_gathers_su(tmp_path / "g.su", cube, grid)
    h, f = su.read_headers(tmp_path / "g.su")
    p = su.apply_scalers(h)
    assert f.ntr == 12 and h["scalco"][0] == -10
    assert p["sx"][4] == 1000 + 12.5 * 11 and p["gx"][5] == 1000 + 12.5 * 11 - 12.5
