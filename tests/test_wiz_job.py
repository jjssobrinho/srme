"""examples/wiz/marmousi_adapt.job against SRME's own adapt stage on the same input.

Runs only when WIZ_TEST_SU (Marmousi-II free-surface shots, SU) and SRME_TEST_PRED (an
SRME prediction in SU, same trace order, e.g. ``<run>/predict/prediction.su``) are set,
and wiz is installed. About 6 minutes on the full Marmousi-II line.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "examples" / "wiz" / "marmousi_adapt.job"
PROFILE = ROOT / "profiles" / "marmousi_ii.yaml"
ENV = ("WIZ_TEST_SU", "SRME_TEST_PRED")

needs_data = pytest.mark.skipif(not all(os.environ.get(v) for v in ENV),
                                reason=f"needs {' and '.join(ENV)}")


def srme_config(root: Path, fs: str, pred: str, offsets: np.ndarray):
    """The SRME adapt stage equivalent to the job: input and target = the ingested
    data (the prediction ingested as a second dataset), shot domain, the same two
    steps with their defaults. The protection curve has a node at every |offset| of
    the data, so its piecewise-linear interpolation is the exact hyperbola the job
    evaluates per trace (the default curve, 12 nodes, is up to ~3 ms off between
    nodes)."""
    from srme import config as cfgmod
    ds = yaml.safe_load(PROFILE.read_text())["dataset"]
    z, v, lead = ds["water_depth"], ds["water_velocity"], 0.05
    h = np.unique(np.abs(offsets)).astype(float)
    curve = [[float(a), float(b)] for a, b in zip(h, np.sqrt((4 * z / v) ** 2 + (h / v) ** 2) - lead)]
    return cfgmod.from_dict({
        "run": {"name": "wizcmp", "root": str(root)},
        "data": {"dir": str(root), "datasets": {"fs": fs, "pred": pred}},
        "ingest": {"hash_mode": "fast"},
        "adapt": {"input": "ingest", "target": "ingest", "domain": "shot", "write_su": False,
                  "workers": max(1, min(4, os.cpu_count() or 1)),
                  "chain": [{"step": "l2_local", "protect": {"curve": curve, "taper": 0.08}},
                            {"step": "wavelet_unary_wiener"}]}})


def test_job_uses_the_profile_water_layer():
    ds = yaml.safe_load(PROFILE.read_text())["dataset"]
    text = JOB.read_text()
    assert f"sqrt((4*{ds['water_depth']}/{ds['water_velocity']:g})**2 + " \
           f"(offset/{ds['water_velocity']:g})**2)" in text
    assert 'protect="wbm_twt-50"' in text                        # SRME's lead, 0.05 s


@needs_data
def test_marmousi_job_equals_srme_adapt(tmp_path):
    wiz = pytest.importorskip("wiz")
    import wiz.modules  # noqa: F401  (built-in modules)
    from wiz.job import build_flow, parse_job

    from conftest import run_steps

    fs, pred = (str(Path(os.environ[v]).resolve()) for v in ENV)
    env = {**os.environ, "TMP": str(tmp_path)}
    build_flow(parse_job(JOB.read_text(), str(JOB), env), str(JOB), base_dir=JOB.parent) \
        .run(progress_interval=60)

    out = wiz.open(tmp_path / "marm_adapt.wiz")
    vecs, hdr = out.read(vectors=["PRIM", "M2"],
                         names=["fldr", "tracf", "offset", "rms_in", "rms_out"])
    assert "M1" not in out.vectors()                              # drop=M1
    cfg = srme_config(tmp_path / "srme", fs, pred, hdr["offset"])
    run_steps(cfg, "ingest adapt")

    # SRME's [shot, channel] cubes, read in the job's trace order (fldr, offset)
    run = tmp_path / "srme" / "wizcmp"
    gt = np.load(run / "ingest" / "geometry_table.npy")
    row = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(gt["fldr"], gt["tracf"]))}
    idx = np.array([row[(int(f), int(t))] for f, t in zip(hdr["fldr"], hdr["tracf"])])
    ishot, ichan = gt["ishot"][idx], gt["ichan"][idx]
    step = run / "adapt" / "01_wavelet_unary_wiener"
    p_est = np.load(step / "p_est.npy", mmap_mode="r")[ishot, ichan]
    matched = np.load(step / "matched.npy", mmap_mode="r")[ishot, ichan]
    np.testing.assert_allclose(vecs["PRIM"], p_est, rtol=1e-5, atol=0)
    np.testing.assert_allclose(vecs["M2"], matched, rtol=1e-5, atol=0)

    # diagnostics: one row per shot; the subtraction removed energy below the multiple
    nshot = len(np.unique(hdr["fldr"]))
    for name in ("l2_local", "wavelet"):
        assert len((tmp_path / f"{name}.csv").read_text().splitlines()) == nshot + 1
    assert np.median(hdr["rms_out"] / hdr["rms_in"]) < 1.0
