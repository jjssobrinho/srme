import numpy as np
import pytest

from conftest import run_steps
from srme import config as cfgmod
from srme import store
from srme.cli import main
from srme.stages import datamatrix, direct, ingest, nearoffset
from srme.store import StageReader, StaleUpstreamError
from srme.testing import synth

CHAIN = "ingest direct nearoffset datamatrix"


def _rewrite_fs(s, factor):
    synth.write(s["dir"] / "fs.su", s["hdr"], (factor * (s["gh"] + s["mult"])).astype(np.float32))


@pytest.fixture
def chain(small_survey):
    run_steps(small_survey["cfg"], CHAIN)
    return small_survey


def test_fresh_chain_is_current(chain):
    cfg = chain["cfg"]
    assert all(store.stale_reasons(cfg, s) == [] for s in CHAIN.split())
    states = {r["stage"]: r["state"] for r in store.status(cfg)}
    assert all(states[s] == "ok" for s in CHAIN.split())
    assert states["predict"] == "missing"
    StageReader(cfg, "datamatrix")


def test_identical_rerun_does_not_invalidate(chain):
    cfg = chain["cfg"]
    ingest.run(cfg, force=True)
    assert store.stale_reasons(cfg, "direct") == []
    StageReader(cfg, "datamatrix")


def test_changed_upstream_makes_downstream_stale(chain):
    cfg = chain["cfg"]
    _rewrite_fs(chain, 2.0)
    ingest.run(cfg, force=True)
    r = store.stale_reasons(cfg, "direct")
    assert len(r) == 1 and "'ingest' changed" in r[0]
    with pytest.raises(StaleUpstreamError, match="Rerun with --force: direct, nearoffset$"):
        StageReader(cfg, "nearoffset")
    rp = store.stale_reasons(cfg, "datamatrix")
    assert any("'nearoffset' is stale" in x for x in rp)
    with pytest.raises(StaleUpstreamError):
        datamatrix.run(cfg, force=True)
    direct.run(cfg, force=True)
    assert store.rerun_from(cfg, "datamatrix") == ["nearoffset", "datamatrix"]
    nearoffset.run(cfg, force=True)
    datamatrix.run(cfg, force=True)
    assert all(store.stale_reasons(cfg, s) == [] for s in CHAIN.split())


def test_allow_stale_is_recorded(chain):
    cfg = chain["cfg"]
    _rewrite_fs(chain, 3.0)
    ingest.run(cfg, force=True)
    nearoffset.run(cfg, force=True, allow_stale=True)
    prov = StageReader(cfg, "nearoffset", allow_stale=True).provenance
    assert "direct" in prov["stale_upstream_allowed"]
    assert store.stale_reasons(cfg, "nearoffset")


def test_removed_upstream_is_stale(chain):
    import shutil
    cfg = chain["cfg"]
    shutil.rmtree(store.stage_dir(cfg, "direct"))
    assert "'direct' no longer exists" in store.stale_reasons(cfg, "nearoffset")[0]


def test_variants_are_independent_stages(chain):
    cfg = chain["cfg"]
    c2 = cfgmod.from_dict(cfgmod.deep_merge(cfg.to_dict(), {"direct": {"method": "mute"}}))
    direct.run(c2, variant="mute")
    c3 = cfgmod.from_dict(cfgmod.deep_merge(cfg.to_dict(), {"nearoffset": {"input": "direct@mute"}}))
    nearoffset.run(c3, variant="mute")
    names = store.existing_stages(cfg)
    assert {"direct@mute", "nearoffset@mute"} <= set(names)
    assert names.index("direct@mute") < names.index("nearoffset@mute") < names.index("datamatrix")
    assert set(StageReader(cfg, "nearoffset@mute").provenance["upstream"]) == {"direct@mute", "ingest"}
    # changing the base direct does not touch the variant chain
    direct.run(cfgmod.from_dict(cfgmod.deep_merge(cfg.to_dict(), {"direct": {"mute_shift": 0.2,
                                                                             "method": "mute"}})),
               force=True)
    assert store.stale_reasons(cfg, "nearoffset@mute") == []
    assert store.stale_reasons(cfg, "nearoffset")


def test_status_cli_and_verify(chain, tmp_path, capsys):
    cfg = chain["cfg"]
    p = tmp_path / "run.yaml"
    cfgmod.dump(cfg, p)
    assert main(["status", "--config", str(p)]) == 0
    arr = store.stage_dir(cfg, "nearoffset") / "gathers.npy"
    a = np.load(arr)
    a[0, 0, 0] += 1
    np.save(arr, a)
    assert main(["status", "--config", str(p), "--verify"]) == 1
    out = capsys.readouterr().out
    assert "modified" in out and "gathers.npy" in out
    _rewrite_fs(chain, 2.0)
    assert main(["ingest", "--config", str(p), "--force"]) == 0
    assert main(["nearoffset", "--config", str(p), "--force"]) == 1
    assert main(["status", "--config", str(p)]) == 1
    out = capsys.readouterr().out
    assert "stale" in out and "rerun with --force, in order: direct, nearoffset, datamatrix" in out
