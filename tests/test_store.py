import numpy as np
import pytest

from srme import config as cfgmod
from srme import store
from srme.cli import main
from srme.stages import ingest, precondition, predict
from srme.store import StageReader, StaleUpstreamError
from srme.testing import synth


def _rewrite_fs(s, factor):
    synth.write(s["dir"] / "fs.su", s["hdr"], (factor * (s["gh"] + s["mult"])).astype(np.float32))


@pytest.fixture
def chain(small_survey):
    cfg = small_survey["cfg"]
    for st in (ingest, precondition, predict):
        st.run(cfg)
    return small_survey


def test_fresh_chain_is_current(chain):
    cfg = chain["cfg"]
    assert all(store.stale_reasons(cfg, s) == [] for s in ("ingest", "precondition", "predict"))
    assert [r["state"] for r in store.status(cfg)] == ["ok", "ok", "ok", "missing", "missing"]
    StageReader(cfg, "predict")                                     # no error


def test_identical_rerun_does_not_invalidate(chain):
    cfg = chain["cfg"]
    ingest.run(cfg, force=True)                                     # same inputs -> same outputs
    assert store.stale_reasons(cfg, "precondition") == []
    StageReader(cfg, "predict")


def test_changed_upstream_makes_downstream_stale(chain):
    cfg = chain["cfg"]
    _rewrite_fs(chain, 2.0)
    ingest.run(cfg, force=True)
    # direct consumer
    r = store.stale_reasons(cfg, "precondition")
    assert len(r) == 1 and "'ingest' changed" in r[0]
    with pytest.raises(StaleUpstreamError, match="Rerun with --force: precondition, predict"):
        StageReader(cfg, "precondition")
    # transitively: predict read ingest directly and via precondition
    rp = store.stale_reasons(cfg, "predict")
    assert any("'ingest' changed" in x for x in rp)
    assert any("'precondition' is stale" in x for x in rp)
    # a downstream stage refuses to run on a stale input...
    with pytest.raises(StaleUpstreamError):
        predict.run(cfg, force=True)
    # ...unless explicitly allowed, which is recorded in its provenance
    precondition.run(cfg, force=True)                               # fixes precondition
    assert store.stale_reasons(cfg, "precondition") == []
    assert store.rerun_from(cfg, "predict") == ["predict"]
    predict.run(cfg, force=True)
    assert all(rw["state"] == "ok" for rw in store.status(cfg)[:3])


def test_allow_stale_is_recorded(chain):
    cfg = chain["cfg"]
    _rewrite_fs(chain, 3.0)
    ingest.run(cfg, force=True)
    predict.run(cfg, force=True, allow_stale=True)
    prov = StageReader(cfg, "predict", allow_stale=True).provenance
    assert "precondition" in prov["stale_upstream_allowed"]
    # predict consumed the stale precondition, so it is still stale (precondition
    # itself is out of date with ingest)
    assert store.stale_reasons(cfg, "predict")


def test_removed_upstream_is_stale(chain):
    import shutil
    cfg = chain["cfg"]
    shutil.rmtree(store.stage_dir(cfg, "precondition"))
    assert "'precondition' no longer exists" in store.stale_reasons(cfg, "predict")[0]


def test_status_cli_and_verify(chain, tmp_path, capsys):
    cfg = chain["cfg"]
    p = tmp_path / "run.yaml"
    cfgmod.dump(cfg, p)
    assert main(["status", "--config", str(p)]) == 0
    # tamper with an output file: --verify detects it
    arr = store.stage_dir(cfg, "precondition") / "pre.npy"
    a = np.load(arr)
    a[0, 0, 0] += 1
    np.save(arr, a)
    assert main(["status", "--config", str(p), "--verify"]) == 1
    out = capsys.readouterr().out
    assert "modified" in out and "pre.npy" in out
    # stale via CLI stage command
    _rewrite_fs(chain, 2.0)
    assert main(["ingest", "--config", str(p), "--force"]) == 0
    assert main(["predict", "--config", str(p), "--force"]) == 1
    assert main(["status", "--config", str(p)]) == 1
    out = capsys.readouterr().out
    assert "stale" in out and "rerun with --force, in order: precondition, predict" in out
