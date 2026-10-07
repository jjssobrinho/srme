import numpy as np
import pytest

from srme import spectral
from srme.precond import datamatrix as dm
from srme.precond import direct, nearoffset, nmo, radon
from conftest import PRE, run_steps
from srme import config as cfgmod
from srme.stages import direct as direct_step
from srme.stages import ingest
from srme.store import StageMissingError, StageReader
from srme.wavelet import ricker

DT = 0.004


def hyperbolic_gather(offsets, nt, events, f0=20.0, dt=DT):
    t = dt * np.arange(nt)
    d = np.zeros((len(offsets), nt))
    for t0, v, a in events:
        tx = np.sqrt(t0**2 + (np.asarray(offsets, float) / v) ** 2)
        d += a * ricker(t[None, :] - tx[:, None], f0)
    return d


EVENTS = [(0.6, 1500, 1.0), (0.95, 1700, -0.6), (1.2, 1500, -0.8),
          (1.5, 2100, 0.5), (1.8, 1550, 0.6), (2.3, 2400, -0.4)]


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---------------------------------------------------------------- direct wave
def test_direct_exact_removal(rng):
    nshot, nchan, nt = 4, 6, 100
    prim = rng.standard_normal((nshot, nchan, nt)).astype(np.float32)
    shotwat = (rng.standard_normal((nchan, nt)) * 1e-6).astype(np.float32)
    fs = (prim + 0.5e6 * shotwat[None]).astype(np.float32)
    out = direct.remove_exact(fs, shotwat, 0.5e6)
    # exact up to float32 rounding of the stored sum
    assert np.max(np.abs(out - prim)) < 1e-6 * np.max(np.abs(fs)) * 4
    with pytest.raises(ValueError):
        direct.remove_exact(fs, shotwat[:-1], 0.5e6)


def test_direct_mute_removes_linear_arrival_keeps_late_event():
    offs = 150 + 25 * np.arange(20)
    nt = 600
    t = DT * np.arange(nt)
    dw = ricker(t[None] - offs[:, None] / 1500, 20)
    late = ricker(t[None] - (offs[:, None] / 1500 + 0.5), 20)
    out = direct.remove_mute((dw + late)[None], offs, DT, 1500, 0.08, 0.04)[0]
    assert np.sum((out - late) ** 2) < 1e-4 * np.sum(dw**2)


# ---------------------------------------------------------------- spectral / NMO
def test_spectral_roundtrip_and_padding(rng):
    x = rng.standard_normal((3, 876))
    nfft = spectral.nfft_for(876, 2.0)
    assert nfft >= 2 * 876
    X = spectral.to_freq(x, nfft, t0=0.1, dt=DT)
    assert np.allclose(spectral.to_time(X, nfft, 876, t0=0.1, dt=DT), x, atol=1e-12)
    bins, f = spectral.freq_bins(nfft, DT, 0, 60)
    assert f[0] == 0 and f[-1] <= 60 and np.allclose(np.diff(f), 1 / (nfft * DT))


def test_nmo_flattens_and_inverts():
    offs = np.array([0.0, 50, 100, 500, 1000])
    d = hyperbolic_gather(offs, 400, [(0.8, 1500, 1.0)])
    c = nmo.nmo(d, offs, DT, [[0, 1500]])
    assert np.all(np.argmax(np.abs(c), axis=1) == 200)       # flat at t0 = 0.8 s
    assert np.allclose(c[0], d[0], atol=1e-6)                  # zero offset unchanged
    back = nmo.inverse_nmo(nmo.nmo(d[:3], offs[:3], DT, [[0, 1500]]), offs[:3], DT, [[0, 1500]])
    assert rel(back, d[:3]) < 0.01


# ---------------------------------------------------------------- Radon
def test_radon_reconstructs_removed_near_offsets():
    """Hyperbolic events (incl. reversed polarity, multiple-like slow events),
    offsets 0..1000 every 50 m, 0..100 m removed and reconstructed."""
    h = 50.0 * np.arange(21)
    true = hyperbolic_gather(h, 700, EVENTS)
    miss = h <= 100
    q = radon.q_axis(-0.4, 0.05, 70)
    c = nmo.nmo(true[~miss], h[~miss], DT, [[0, 1500]], max_stretch=1.0)
    pc, misfit = radon.interpolate(c, h[~miss], h[miss], DT, q, 1000.0, 70.0, 1e-3, 3)
    pred = nmo.inverse_nmo(pc, h[miss], DT, [[0, 1500]])
    err = rel(pred, true[miss])
    assert err < 0.03, err                 # stated threshold: 3 % rms (observed ~1.5 %)
    assert misfit < 0.01


def test_radon_sparse_beats_or_matches_plain_ls():
    h = 50.0 * np.arange(21)
    true = hyperbolic_gather(h, 700, EVENTS)
    miss = h <= 100
    q = radon.q_axis(-0.4, 0.05, 70)
    c = nmo.nmo(true[~miss], h[~miss], DT, [[0, 1500]])
    errs = []
    for it in (0, 3):
        pc, _ = radon.interpolate(c, h[~miss], h[miss], DT, q, 1000.0, 70.0, 1e-3, it)
        errs.append(rel(nmo.inverse_nmo(pc, h[miss], DT, [[0, 1500]]), true[miss]))
    assert errs[1] <= errs[0] * 1.1


# ---------------------------------------------------------------- gather orchestration
def _survey_1d(nshot=24, nchan=34, nt=650, dx=25.0, off0=150.0, events=EVENTS):
    """1D earth: every shot gather identical. Returns cube, full truth, offsets."""
    offs = off0 + dx * np.arange(nchan)
    j0 = int(off0 / dx)
    hfull = dx * np.arange(j0 + nchan)
    full = hyperbolic_gather(hfull, nt, events)
    cube = np.broadcast_to(full[j0:], (nshot, nchan, nt)).astype(np.float32)
    return cube, full, offs, j0


def test_nearoffset_cmp_reconstruction_and_fallback():
    nshot = 24
    cube, truth, offs, j0 = _survey_1d(nshot=nshot)
    present = np.ones(cube.shape[:2], bool)
    shot_grid = 200 + np.arange(nshot)
    p = nearoffset.Params(velocity=[[0, 1500]], fit_offset_max=1000.0, min_fold=8)
    res = nearoffset.reconstruct(cube, present, shot_grid, offs, 25.0, DT, p,
                                 cable_side=-1, holdout_every=5)
    # measured traces untouched
    assert np.array_equal(res.full[:, j0:], cube)
    assert np.all(res.flags[:, j0:] == nearoffset.MEASURED)
    # every target reconstructed; CMP domain for most, shot domain at the line end
    tgt = res.flags[:, :j0]
    assert np.all(tgt != nearoffset.MISSING)
    assert np.all(tgt[:8] == nearoffset.REC_CMP)
    assert np.all(tgt[-1] == nearoffset.REC_SHOT)       # last shot: CMPs have no traces
    for i in (0, 10, nshot - 1):
        assert rel(res.full[i, :j0], truth[:j0]) < 0.03
    assert res.stats["holdout_n"] > 0 and res.stats["holdout_err_median"] < 0.05


def test_nearoffset_shot_domain_and_missing_trace():
    cube, truth, offs, j0 = _survey_1d(nshot=4)
    present = np.ones(cube.shape[:2], bool)
    present[1, 2] = False
    cube = cube.copy()
    cube[1, 2] = 0
    p = nearoffset.Params(velocity=[[0, 1500]], domain="shot")
    res = nearoffset.reconstruct(cube, present, 10 + np.arange(4), offs, 25.0, DT, p)
    assert np.all(res.flags[:, :j0] == nearoffset.REC_SHOT)
    assert res.flags[1, j0 + 2] == nearoffset.MISSING
    assert rel(res.full[1, :j0], truth[:j0]) < 0.03


# ---------------------------------------------------------------- reciprocity / data matrix
def test_reciprocity_mapping_toy_geometry():
    """5 shots on nodes 4..8, offsets j = 0..3 behind the source, grid 0..9.
    Trace (s, j) carries a symmetric function of its two positions, so a
    correct reciprocal fill reproduces f(x_r, x_s) everywhere it is filled."""
    shot_grid = np.arange(4, 9)
    nfull, ngrid = 4, 10
    tflags = np.ones((5, nfull), np.int8)
    tflags[:, 0] = nearoffset.REC_CMP          # zero offset reconstructed
    tflags[2, 3] = nearoffset.MISSING
    src, flags = dm.build_index(shot_grid, ngrid, tflags, cable_side=-1)
    f = lambda a, b: (a + b) * 100 + (a - b) ** 2               # symmetric
    vals = np.array([[f(g, g - j) for j in range(nfull)] for g in shot_grid], float)
    P = np.where(src >= 0, vals.ravel()[np.maximum(src, 0)], np.nan)
    for r in range(ngrid):
        for s, g in enumerate(shot_grid):
            if src[r, s] >= 0:
                assert P[r, s] == f(r, g)
    # explicit mapping: shot at node 5 (s=1), receiver ahead at node 7 <- shot 7 (s=3), j=2
    assert src[7, 1] == 3 * nfull + 2 and flags[7, 1] == dm.RECIP_MEASURED
    assert flags[5, 1] == dm.RECONSTRUCTED and flags[4, 1] == dm.MEASURED
    # receiver ahead at node 9: no shot there -> gap; beyond max offset -> outside
    assert flags[9, 2] == dm.GAP and src[9, 2] == -1     # shot node 6, j = 3 ahead
    assert flags[0, 0] == dm.OUTSIDE                      # node 0 is 4 away from node 4
    # missing trace (shot s=2 at node 6, j=3 -> node 3) is a gap
    assert flags[3, 2] == dm.GAP
    # square block on shot nodes is symmetric where both entries exist
    K = P[shot_grid]
    both = ~np.isnan(K) & ~np.isnan(K.T)
    assert np.array_equal(K[both], K.T[both])
    # reciprocal of a reconstructed zero-offset trace is the trace itself
    assert np.all(flags[shot_grid, np.arange(5)] == dm.RECONSTRUCTED)


def test_reciprocity_disabled_leaves_outside():
    shot_grid = np.arange(4, 9)
    _, flags = dm.build_index(shot_grid, 10, np.ones((5, 4), np.int8), reciprocity=False)
    assert not np.isin(flags, [dm.RECIP_MEASURED, dm.RECIP_RECONSTRUCTED, dm.GAP]).any()


def test_assemble_and_extract_roundtrip(rng):
    shot_grid = np.arange(4, 9)
    nshot, nfull, nf = 5, 4, 7
    spectra = (rng.standard_normal((nshot, nfull, nf))
               + 1j * rng.standard_normal((nshot, nfull, nf))).astype(np.complex64)
    src, flags = dm.build_index(shot_grid, 10, np.ones((nshot, nfull), np.int8))
    P = np.zeros((nf, 10, nshot), np.complex64)
    dm.assemble(P, spectra, src, freq_block=3)
    back = dm.extract_gathers(P, shot_grid, np.arange(nfull))       # [f, s, j]
    assert np.array_equal(np.moveaxis(back, 0, -1), spectra)
    # reciprocal entry equals the source trace's spectrum
    assert np.array_equal(P[:, 7, 1], spectra[3, 2])


def test_offset_taper_weights():
    dx, hmax, taper = 25.0, 25.0 * 20, 100.0
    shot_grid = np.array([20, 30])
    w = dm.offset_taper_weights(50, shot_grid, dx, hmax, taper)
    assert w.shape == (50, 2)
    h = dx * np.abs(np.arange(50) - 20)
    assert np.all(w[h <= hmax - taper, 0] == 1)                 # untouched inside
    assert np.all(w[h > hmax, 0] < 1e-6)                        # beyond the cable: zero
    ramp = w[(h > hmax - taper) & (h <= hmax), 0]
    assert np.all((ramp > 0) & (ramp < 1))                      # cosine roll-off, both sides
    assert np.allclose(w[:, 0][20 - 15:20], w[:, 0][21:36][::-1])


def test_datamatrix_offset_taper_step(small_survey):
    cfg = small_survey["cfg"]
    run_steps(cfg, PRE)
    P0 = np.asarray(StageReader(cfg, "datamatrix").array("P_f"))
    cfg.datamatrix.offset_taper = 50.0
    from srme.stages import datamatrix as dm_step
    dm_step.run(cfg, force=True)
    r = StageReader(cfg, "datamatrix")
    meta, P1 = r.json("datamatrix.json"), np.asarray(r.array("P_f"))
    assert meta["offset_taper"] == 50.0
    wt = dm.offset_taper_weights(meta["ngrid"], meta["shot_grid"], meta["dx"],
                                 meta["dx"] * (meta["nfull"] - 1), 50.0)
    assert np.allclose(P1, P0 * wt[None])
    assert not np.allclose(P1, P0)


# ---------------------------------------------------------------- steps
def test_preconditioning_steps(small_survey):
    s = small_survey
    cfg = s["cfg"]
    with pytest.raises(StageMissingError):
        direct_step.run(cfg)
    run_steps(cfg, "ingest direct nearoffset datamatrix")
    fs = (s["gh"] + s["mult"]).reshape(s["nshot"], s["nchan"], s["ns"])
    # direct: exact model subtraction, fitted factor reported
    rd = StageReader(cfg, "direct")
    expect = fs.astype(np.float64) - 0.5e6 * s["shotwat"].astype(np.float64)[None]
    assert np.allclose(rd.array("data"), expect, atol=1e-5 * np.abs(expect).max())
    dq = rd.json("direct_qc.json")
    assert dq["method"] == "model" and dq["scale_used"] == 0.5e6 and "fitted_factor" in dq
    # nearoffset: gather set on the full offset axis
    rn = StageReader(cfg, "nearoffset")
    pre, flags, grid = rn.array("gathers"), rn.array("flags"), rn.json("grid.json")
    j0 = 6
    assert pre.shape == (s["nshot"], j0 + s["nchan"], s["ns"])
    assert np.array_equal(pre[:, j0:], rd.array("data"))
    assert np.all(flags[:, j0:] == 1) and np.all(flags[:, :j0] == 3)   # low fold: shot domain
    assert grid["offset_step"] == 1 and grid["dx"] == 25.0
    # datamatrix: an entry equals the spectrum of its source trace
    rm = StageReader(cfg, "datamatrix")
    meta, P = rm.json("datamatrix.json"), rm.array("P_f")
    assert P.shape == (len(meta["freqs"]), meta["ngrid"], s["nshot"])
    assert meta["nfft"] >= 2 * s["ns"] and meta["freqs"][-1] <= 60
    sg = np.array(meta["shot_grid"])
    X = spectral.to_freq(pre[2, j0 + 3], meta["nfft"], np.array(meta["freq_bins"]))
    assert np.allclose(P[:, sg[2] - (j0 + 3), 2], X, rtol=1e-5, atol=1e-5 * np.abs(X).max())
    assert "coverage" in rm.json("datamatrix_qc.json")
    assert set(rm.provenance["upstream"]) == {"nearoffset"}


def test_direct_methods_and_scale_fit(small_survey):
    from srme.testing import synth
    s = small_survey
    fs = (s["gh"] + s["mult"]).reshape(s["nshot"], s["nchan"], s["ns"]) + 0.5e6 * s["shotwat"][None]
    synth.write(s["dir"] / "fs.su", s["hdr"], fs.reshape(-1, s["ns"]).astype(np.float32))
    run_steps(s["cfg"], "ingest")
    # data built with 0.5e6 * model: a profile scale of 0.4e6 is fitted to factor 1.25
    raw = cfgmod.deep_merge(s["cfg"].to_dict(), {"dataset": {"direct_model": {
        "scale": 0.4e6, "scale_mode": "fit"}}, "direct": {"fit_max_offset": 1e9}})
    cfg = cfgmod.from_dict(raw)
    direct_step.run(cfg, variant="fit")
    q = StageReader(cfg, "direct@fit").json("direct_qc.json")
    assert q["fitted_factor"] == pytest.approx(1.25, rel=1e-3)
    assert q["scale_used"] == pytest.approx(0.4e6 * q["fitted_factor"])
    # mute and none
    for m in ("mute", "none"):
        c = cfgmod.from_dict(cfgmod.deep_merge(s["cfg"].to_dict(), {"direct": {"method": m}}))
        direct_step.run(c, variant=m)
        assert StageReader(c, f"direct@{m}").json("direct_qc.json")["method"] == m
    fs_in = StageReader(s["cfg"], "ingest").array("fs")
    assert np.array_equal(StageReader(s["cfg"], "direct@none").array("data"), fs_in)
    # method model without a model file is a config error
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.from_dict({"direct": {"method": "model"}})
