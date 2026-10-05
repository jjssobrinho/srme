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
                 "datasets": {"fs": "fs.su", "gh": "gh.su", "mult": "mult.su"},
                 "shotwat": "shotwat.rsf"},
    })
    return {"cfg": cfg, "hdr": hdr, "gh": gh, "mult": mult, "shotwat": shotwat,
            "nshot": nshot, "nchan": nchan, "ns": ns, "dir": data_dir}


# ---- analytic water-layer survey shared by predict/adapt tests -----------------
LAYER = {"nshot": 56, "nchan": 36, "ns": 500, "dt": 0.004, "s_true": 5.0e3}


def layer_cfg(root, data_dir, **sections):
    raw = {"run": {"name": "p", "root": str(root)},
           "data": {"dir": str(data_dir), "shotwat": "shotwat.rsf",
                    "datasets": {"fs": "fs.su", "gh": "gh.su", "mult": "mult.su"}},
           "precondition": {"nearoffset": {"holdout_qc": False}}}
    raw.update({k: v for k, v in sections.items() if v})
    return cfgmod.from_dict(raw)


@pytest.fixture(scope="session")
def layer_survey(tmp_path_factory):
    """fs/gh/mult SU + shotwat for a 1D water layer (image method, every shot identical)."""
    from srme.testing import layer
    tmp = tmp_path_factory.mktemp("layer")
    layer.write_survey(tmp, LAYER["nshot"], LAYER["nchan"], LAYER["ns"], LAYER["dt"],
                       LAYER["s_true"])
    return tmp
