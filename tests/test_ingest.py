import json

import numpy as np
import pytest

from srme import config as cfgmod
from srme import geometry as geo
from srme.cli import main
from srme.io import su
from srme.stages import ingest
from srme.store import StageExistsError, StageReader, stage_dir
from srme.testing import synth


def test_ingest_end_to_end(small_survey):
    s = small_survey
    cfg = s["cfg"]
    ingest.run(cfg)
    r = StageReader(cfg, "ingest")
    g = geo.Geometry.from_dict(r.json("geometry.json"))
    assert (g.nshot, g.nchan, g.ns) == (s["nshot"], s["nchan"], s["ns"])
    for name, ref in [("gh", s["gh"]), ("mult", s["mult"]), ("fs", s["gh"] + s["mult"])]:
        cube = r.array(name)
        assert cube.shape == (s["nshot"], s["nchan"], s["ns"])
        assert np.array_equal(cube.reshape(-1, s["ns"]), ref)
    assert np.array_equal(r.array("direct_model"), s["shotwat"])
    # headers stored bit-exactly
    raw = r.array("headers_fs")
    raw_in, _, _ = su.read_su(s["dir"] / "fs.su")
    assert np.array_equal(raw, raw_in)
    qc = r.json("geometry_qc.json")
    assert qc["ok"] and qc["summary"]["shots"] == s["nshot"]
    prov = r.provenance
    assert {"inputs", "config", "code", "outputs_sha256", "started", "finished"} <= set(prov)
    assert len(prov["inputs"]) == 5          # 3 SU + direct-model RSF header + binary
    assert all(len(i["sha256"]) == 64 for i in prov["inputs"])
    assert "fs.npy" in prov["outputs_sha256"]
    assert (r.path / "stage.log").exists() and (r.path / "config.resolved.yaml").exists()
    lines = (r.path / "stage.log").read_text().splitlines()
    assert all(json.loads(x)["msg"] for x in lines)


def test_ingest_refuses_overwrite_then_force(small_survey):
    cfg = small_survey["cfg"]
    ingest.run(cfg)
    first = StageReader(cfg, "ingest").provenance["finished"]
    with pytest.raises(StageExistsError):
        ingest.run(cfg)
    ingest.run(cfg, force=True)
    prov = StageReader(cfg, "ingest").provenance
    assert prov["replaced"]["finished"] == first


def test_ingest_shot_subset(small_survey):
    cfg = small_survey["cfg"]
    cfg.data.fldr_min, cfg.data.fldr_max = 2, 4
    ingest.run(cfg)
    r = StageReader(cfg, "ingest")
    g = geo.Geometry.from_dict(r.json("geometry.json"))
    assert g.nshot == 3 and g.shot_x[0] == 4025
    assert np.array_equal(r.array("gh").reshape(-1, small_survey["ns"]),
                          small_survey["gh"][small_survey["nchan"]:4 * small_survey["nchan"]])


def test_ingest_missing_trace_zero_filled(tmp_path, small_survey):
    s = small_survey
    keep = np.ones(len(s["hdr"]), bool)
    keep[9] = False
    for name, d in [("fs", s["gh"] + s["mult"]), ("gh", s["gh"]), ("mult", s["mult"])]:
        synth.write(s["dir"] / f"{name}.su", s["hdr"][keep], d[keep])
    ingest.run(s["cfg"])
    r = StageReader(s["cfg"], "ingest")
    tm = r.array("trace_map")
    assert tm[1, 1] == -1 and (tm >= 0).sum() == len(s["hdr"]) - 1
    assert np.all(r.array("gh")[1, 1] == 0)
    assert r.json("geometry_qc.json")["summary"]["missing_traces"] == 1


def test_ingest_fails_on_bad_geometry_and_leaves_no_stage(small_survey):
    s = small_survey
    h = s["hdr"].copy()
    h["gx"][3] += 7
    synth.write(s["dir"] / "fs.su", h, s["gh"] + s["mult"])
    with pytest.raises(ingest.GeometryError, match="off_grid"):
        ingest.run(s["cfg"])
    assert not stage_dir(s["cfg"], "ingest").exists()
    partial = list(stage_dir(s["cfg"], "ingest").parent.glob(".ingest.tmp-*"))
    assert partial and (partial[0] / "geometry_qc.md").exists()


def test_ingest_detects_dataset_geometry_mismatch(small_survey):
    s = small_survey
    h = s["hdr"].copy()
    h["sx"][0] += 25
    synth.write(s["dir"] / "gh.su", h, s["gh"])
    with pytest.raises(ingest.GeometryError, match="gh_sx_differs"):
        ingest.run(s["cfg"])


def test_ingest_big_endian_input(small_survey):
    s = small_survey
    synth.write(s["dir"] / "gh.su", s["hdr"], s["gh"], byteorder=">")
    ingest.run(s["cfg"])
    r = StageReader(s["cfg"], "ingest")
    assert np.array_equal(r.array("gh").reshape(-1, s["ns"]), s["gh"])
    assert r.meta("headers_gh")["byteorder"] == ">"


def test_cli_ingest_and_surange(small_survey, tmp_path, capsys):
    s = small_survey
    cfg_path = tmp_path / "run.yaml"
    cfgmod.dump(s["cfg"], cfg_path)
    assert main(["ingest", "--config", str(cfg_path)]) == 0
    assert main(["ingest", "--config", str(cfg_path)]) == 1      # refuses overwrite
    assert main(["surange", str(s["dir"] / "fs.su"), "--ntr", "10"]) == 0
    out = capsys.readouterr().out
    assert "tracf" in out and "48 traces in file" in out


def test_config_rejects_unknown_keys():
    with pytest.raises(cfgmod.ConfigError, match="unknown"):
        cfgmod.from_dict({"data": {"dirr": "x"}})
    with pytest.raises(cfgmod.ConfigError, match="unknown"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"win_xx": 3}}]}})
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.from_dict({"data": {"fldr_min": "a"}})
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.from_dict({"data": {"datasets": {"gh": "x.su"}}})
    c = cfgmod.from_dict({"ingest": {"grid_tol": 1}})
    assert c.ingest.grid_tol == 1.0
