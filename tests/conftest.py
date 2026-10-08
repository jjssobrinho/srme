import os

# Single-threaded BLAS/OpenMP for the whole suite (the machine is shared with a
# modelling campaign). Must be set before numpy is imported anywhere.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from srme import config as cfgmod  # noqa: E402
from srme.testing import synth  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def small_survey(tmp_path):
    """Tiny fs/gh/mult SU triplet + shotwat RSF with campaign-like geometry."""
    from srme.io import rsf
    nshot, nchan, ns = 6, 8, 32
    hdr = synth.streamer_headers(nshot=nshot, nchan=nchan, ns=ns)
    gh = synth.random_data(len(hdr), ns, seed=1)
    mult = synth.random_data(len(hdr), ns, seed=2)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    synth.write(data_dir / "fs.su", hdr, gh + mult)
    synth.write(data_dir / "gh.su", hdr, gh)
    synth.write(data_dir / "mult.su", hdr, mult)
    shotwat = synth.random_data(nchan, ns, seed=3)
    rsf.write_rsf(data_dir / "shotwat.rsf", shotwat, axes=[{"d": 0.004}, {"o": 1, "d": 1}])
    cfg = cfgmod.from_dict({
        "run": {"name": "t", "root": str(tmp_path / "runs")},
        "data": {"dir": str(data_dir),
                 "datasets": {"fs": "fs.su", "gh": "gh.su", "mult": "mult.su"}},
        "dataset": {"wavelet": {"f0": 18.0},
                    "direct_model": {"file": "shotwat.rsf", "scale": 0.5e6}},
    })
    return {"cfg": cfg, "hdr": hdr, "gh": gh, "mult": mult, "shotwat": shotwat,
            "nshot": nshot, "nchan": nchan, "ns": ns, "dir": data_dir}


# ---- analytic water-layer survey shared by predict/adapt tests -----------------
LAYER = {"nshot": 56, "nchan": 36, "ns": 500, "dt": 0.004, "s_true": 5.0e3}


def layer_cfg(root, data_dir, **sections):
    """Config for the analytic layer survey; ``sections`` are deep-merged on top."""
    raw = {"run": {"name": "p", "root": str(root)},
           "data": {"dir": str(data_dir),
                    "datasets": {"fs": "fs.su", "gh": "gh.su", "mult": "mult.su"}},
           "dataset": {"water_depth": 450.0, "wavelet": {"f0": 18.0},
                       "direct_model": {"file": "shotwat.rsf", "scale": 0.5e6}},
           "nearoffset": {"holdout_qc": False},
           # the do-no-harm gate on 2 gathers (its own test asks for more): keeps QC tests fast
           "qc": {"gate": {"ngathers": 2}}}
    return cfgmod.from_dict(cfgmod.deep_merge(raw, {k: v for k, v in sections.items() if v}))


def run_steps(cfg, steps, **kw):
    """Run steps in order (module names), e.g. run_steps(cfg, "ingest direct nearoffset")."""
    from srme.cli import step_module
    for st in steps.split() if isinstance(steps, str) else steps:
        step_module(st).run(cfg, **kw)


PRE = "ingest direct nearoffset datamatrix"
PREDICT = PRE + " operator predict"


@pytest.fixture(scope="session")
def layer_survey(tmp_path_factory):
    """fs/gh/mult SU + shotwat for a 1D water layer (image method, every shot identical)."""
    from srme.testing import layer
    tmp = tmp_path_factory.mktemp("layer")
    layer.write_survey(tmp, LAYER["nshot"], LAYER["nchan"], LAYER["ns"], LAYER["dt"],
                       LAYER["s_true"])
    return tmp
