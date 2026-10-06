import numpy as np
import pytest

from conftest import LAYER, layer_cfg
from srme import config as cfgmod
from srme.precond import regrid
from srme.stages import ingest, precondition, predict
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
        cfgmod.from_dict({"precondition": {"regrid": {"factor": 2}},
                          "predict": {"iterations": 2}})


def test_regrid_stage_end_to_end(tmp_path, layer_survey):
    """factor 2 on the analytic layer: data matrix on 12.5 m, prediction output on the
    original 25 m traces, at least as good as factor 1."""
    def run(factor, root):
        cfg = layer_cfg(root, layer_survey,
                        precondition={"nearoffset": {"holdout_qc": False},
                                      "regrid": {"factor": factor, "holdout_every": 20,
                                                 "write_su": factor == 2}})
        for st in (ingest, precondition, predict):
            st.run(cfg)
        return cfg

    c1, c2 = run(1, tmp_path / "r1"), run(2, tmp_path / "r2")
    d2 = StageReader(c2, "precondition").json("datamatrix.json")
    n, ch = LAYER["nshot"], LAYER["nchan"]
    assert d2["dx"] == 12.5 and d2["regrid_factor"] == 2
    assert len(d2["shot_grid"]) == 2 * n - 1 and d2["offset_step"] == 2
    pre_f = StageReader(c2, "precondition").array("pre_fine")
    pre = StageReader(c2, "precondition").array("pre")
    assert np.array_equal(pre_f[0::2, 0::2], pre)
    assert (StageReader(c2, "precondition").path / "pre_fine.su").exists()
    mult = np.asarray(StageReader(c1, "ingest").array("mult"))
    sl = (slice(n // 2 - 4, n // 2 + 4), slice(None), slice(int(1.1 / DT), None))

    def corr(cfg):
        p = np.asarray(StageReader(cfg, "predict").array("pred"))
        assert p.shape == (n, ch, LAYER["ns"])
        a, b = p[sl].ravel().astype(float), mult[sl].ravel().astype(float)
        return float(a @ b / np.sqrt((a @ a) * (b @ b)))

    c_1, c_2 = corr(c1), corr(c2)
    print(f"layer corr(pred, mult): factor 1 {c_1:.4f}, factor 2 {c_2:.4f}")
    assert c_2 > 0.93 and c_2 >= c_1 - 0.01
