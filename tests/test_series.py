"""N-term SRME series (srme/predict/series.py, THEORY 7)."""

import tracemalloc
from math import comb

import numpy as np
import pytest

from conftest import layer_cfg
from srme import config as cfgmod
from srme import spectral
from srme.predict import series, srme
from srme.stages import operator as operator_step
from srme.stages import predict
from srme.store import StageReader


def square_inner(n):
    return srme.Inner(np.arange(n), np.arange(n), 1.0)


def coeff(k, N):
    return 1 - (-1) ** N * comb(k - 1, N)


def test_partial_sum_coefficients_on_known_orders(rng):
    """P = sum_k T_k with T_k = P0 (A P0)^k: the N-term partial sum equals
    sum_k c_k T_k, c_k = 1 - (-1)^N C(k-1, N) (THEORY 7 table)."""
    n, K = 12, 40
    P0 = 0.15 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(n)
    A = 0.8 + 0.3j
    T = [P0]
    for _ in range(K):
        T.append(T[-1] @ (A * P0))
    P = sum(T)
    for N in (1, 2, 3, 4):
        S, M = 0, P
        for k in range(1, N + 1):
            M = M @ (A * P)
            S = S + (-1) ** (k + 1) * M
        expect = sum(coeff(k, N) * T[k] for k in range(1, K + 1))
        assert np.linalg.norm(S - expect) <= 1e-10 * np.linalg.norm(expect)
    assert [coeff(k, 2) for k in range(1, 6)] == [1, 1, 0, -2, -5]
    assert [coeff(k, 4) for k in range(1, 6)] == [1, 1, 1, 1, 0]


def _record_problem(rng, n=10, ns=64):
    """Spectra of record-length traces (so a time cut leaves P unchanged)."""
    nfft = 2 * ns
    bins = np.arange(nfft // 2 + 1)
    x = rng.standard_normal((n, n, ns)) * np.exp(-np.arange(ns) / 20.0)
    P = np.moveaxis(spectral.to_freq(x.reshape(n * n, ns), nfft, bins).reshape(n, n, -1), -1, 0)
    A = 0.04 * (1 + 0.5j) * np.ones(len(bins))
    return P.astype(np.complex64), A, nfft, bins, ns


def _engine_sum(P, A, inner, N, nfft, bins, ns, work_dir=None, block=8):
    S = np.zeros(P.shape, np.complex128)
    signs = series.partial_sum_signs(N)

    def on(n, sl, Tb):
        S[sl] += signs[n - 1] * Tb
    series.run(series.ArrayStore(P), A, inner, N, on, nfft=nfft, bins=bins, ns=ns,
               freq_block=block, work_dir=work_dir)
    return S


def test_iteration_reproduces_partial_sums(rng):
    P, A, nfft, bins, ns = _record_problem(rng)
    inner = square_inner(P.shape[1])
    cut = lambda Z: srme.window_time(Z, nfft, bins, ns)
    for N in (2, 3, 4):
        P0, _ = srme.iterate(P, A, inner, N, window=cut, freq_block=8)
        M_it = (P - P0).astype(np.complex64)
        M_se = _engine_sum(P, A, inner, N, nfft, bins, ns).astype(np.complex64)
        cut(M_it)
        cut(M_se)
        assert np.linalg.norm(M_it - M_se) <= 1e-5 * np.linalg.norm(M_se), N


def test_one_term_is_the_one_pass_block_product(rng):
    P, A, nfft, bins, ns = _record_problem(rng)
    inner = square_inner(P.shape[1])
    S = _engine_sum(P, A, inner, 1, nfft, bins, ns)
    ref = np.concatenate([srme.predict_block(P[f0:f0 + 8], A[f0:f0 + 8], inner)
                          for f0 in range(0, P.shape[0], 8)])
    assert np.array_equal(S, ref)


def test_memory_does_not_grow_with_terms(rng, tmp_path):
    P, A, nfft, bins, ns = _record_problem(rng, n=24, ns=128)
    inner = square_inner(P.shape[1])
    np.save(tmp_path / "P.npy", P)
    peaks = {}
    for N in (2, 4):
        tracemalloc.start()
        series.run(series.ArrayStore(path=tmp_path / "P.npy"), A, inner, N, lambda *a: None,
                   nfft=nfft, bins=bins, ns=ns, freq_block=8, work_dir=tmp_path)
        peaks[N] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    print(f"traced peak: N=2 {peaks[2] / 1e6:.2f} MB, N=4 {peaks[4] / 1e6:.2f} MB, "
          f"P {P.nbytes / 1e6:.2f} MB")
    assert peaks[4] <= 1.05 * peaks[2]
    assert not list(tmp_path.glob("_term*.tmp.npy"))           # temporaries removed


def test_edge_weights():
    x = np.linspace(0.0, 10000.0, 401)
    w = series.edge_weights(x, 0.0, 10000.0, 3000.0, 0.4)
    assert w[0] == pytest.approx(0.4) and w[-1] == pytest.approx(0.4)
    assert np.all(w[(x >= 3000) & (x <= 7000)] == 1.0) and np.all((w >= 0.4) & (w <= 1.0))


def test_series_validation():
    E = cfgmod.ConfigError
    for bad, msg in (({"series_terms": 0}, "series_terms"), ({"series_terms": 3, "order": 2}, "series"),
                     ({"series_terms": 2, "series_edge_damping": {}}, "series_terms >= 3"),
                     ({"save_terms": True}, "save_terms"), ({"order": 2, "save_matrix": True}, "order 2")):
        with pytest.raises(E, match=msg):
            cfgmod.from_dict({"predict": bad})


# ---------------------------------------------------------------- stage, analytic layer
@pytest.fixture(scope="module")
def layer_series(tmp_path_factory, layer_survey):
    from conftest import PRE, run_steps
    root = tmp_path_factory.mktemp("series")
    cfg = layer_cfg(root, layer_survey)
    run_steps(cfg, PRE)
    operator_step.run(cfg)
    return root, layer_survey


def test_streamed_order2_equals_direct_computation(layer_series):
    root, data = layer_series
    cfg = layer_cfg(root, data, predict={"order": 2})
    predict.run(cfg, variant="o2")
    out = np.asarray(StageReader(cfg, "predict@o2").array("pred_full"))
    rd = StageReader(cfg, "datamatrix")
    meta = rd.json("datamatrix.json")
    P = np.asarray(rd.array("P_f"))
    A = np.asarray(StageReader(cfg, "operator").array("A"))
    inner = srme.Inner.from_shots(np.asarray(meta["shot_grid"]), meta["dx"])
    M1 = srme.predict_block(P, A, inner).astype(np.complex64)
    srme.window_time(M1, meta["nfft"], np.asarray(meta["freq_bins"]), meta["ns"])
    M2 = srme.predict_block(P, A, inner, M1)
    from srme.precond import datamatrix as dm
    cols = np.asarray(meta["orig_shot_index"])
    sg = np.asarray(meta["shot_grid"])[cols]
    offs = meta["offset_step"] * np.arange(meta["nfull_orig"])
    G = np.moveaxis(dm.extract_gathers(M2, sg, offs, meta["cable_side"], columns=cols), 0, -1)
    ref = spectral.to_time(G.astype(np.complex64), meta["nfft"], meta["ns"],
                           np.asarray(meta["freq_bins"]), meta["t0"], meta["dt"]).astype(np.float32)
    assert np.array_equal(out, ref)


def test_series_stage_terms_and_damping(layer_series):
    root, data = layer_series
    cfg = layer_cfg(root, data, predict={"series_terms": 3, "save_terms": True})
    predict.run(cfg, variant="s3")
    r = StageReader(cfg, "predict@s3")
    t = [np.asarray(r.array(f"term{n}"), np.float64) for n in (1, 2, 3)]
    pred = np.asarray(r.array("pred"), np.float64)
    assert np.abs(pred - (t[0] - t[1] + t[2])).max() <= 1e-5 * np.abs(pred).max()
    assert r.json("prediction_qc.json")["series_terms"] == 3
    # damping: only the k >= 3 contribution changes, by the per-shot weight
    cfgd = layer_cfg(root, data, predict={"series_terms": 3, "series_edge_damping":
                                          {"length": 300.0, "value": 0.0}})
    predict.run(cfgd, variant="s3d")
    pd = np.asarray(StageReader(cfgd, "predict@s3d").array("pred"), np.float64)
    from srme.geometry import Geometry
    g = Geometry.from_dict(StageReader(cfg, "ingest").json("geometry.json"))
    wgt = series.edge_weights(g.shot_x, g.shot_x.min(), g.shot_x.max(), 300.0, 0.0)
    expect = t[0] - t[1] + wgt[:, None, None] * t[2]
    assert np.abs(pd - expect).max() <= 1e-5 * np.abs(pd).max()
    assert wgt[0] == 0.0 and np.isclose(pd[0], t[0][0] - t[1][0], atol=1e-5 * np.abs(pd).max()).all()
