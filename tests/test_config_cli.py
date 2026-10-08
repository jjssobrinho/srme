from pathlib import Path

import pytest
import yaml

from conftest import layer_cfg
from srme import config as cfgmod
from srme.cli import chain, main, with_variant
from srme.store import StageReader, existing_stages

ROOT = Path(__file__).resolve().parents[1]


def test_include_profile_and_overrides(tmp_path):
    (tmp_path / "prof.yaml").write_text(yaml.safe_dump({
        "data": {"dir": "/data", "datasets": {"fs": "a.su", "gh": "b.su"}},
        "dataset": {"water_depth": 300.0, "wavelet": {"f0": 20.0}},
        "adapt": {"chain": [{"params": {"win_x": 20}}]}}))
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "include": "prof.yaml", "run": {"name": "x"},
        "dataset": {"wavelet": {"type": "estimated"}}}))
    cfg = cfgmod.load(tmp_path / "run.yaml", ["adapt.chain.0.params.method=l1",
                                             "adapt.chain.1.params.target=residual",
                                             "operator.antialias_offsets=[1000, 2000]",
                                             "data.fldr_min=5"])
    assert cfg.data.dir == "/data" and cfg.data.datasets == {"fs": "a.su", "gh": "b.su"}
    assert cfg.dataset.water_depth == 300.0
    assert cfg.dataset.wavelet.f0 == 20.0 and cfg.dataset.wavelet.type == "estimated"
    assert cfg.adapt.chain[0].params == {"win_x": 20, "method": "l1"}
    assert cfg.adapt.chain[1].step == "l2_local" and cfg.adapt.chain[1].params == {"target": "residual"}
    assert cfg.operator.antialias_offsets == [1000.0, 2000.0] and cfg.data.fldr_min == 5
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.load(tmp_path / "run.yaml", ["nonsense"])


def test_derived_defaults():
    c = cfgmod.from_dict({"dataset": {"water_velocity": 1480.0}})
    assert c.nmo_velocity() == [[0.0, 1480.0]] and c.mute_velocity() == 1480.0
    c = cfgmod.from_dict({"dataset": {"water_velocity": 1480.0},
                          "nearoffset": {"velocity": [[0, 1600]]}, "direct": {"mute_velocity": 1700}})
    assert c.nmo_velocity() == [[0.0, 1600.0]] and c.mute_velocity() == 1700.0


def test_shipped_configs_load():
    for f in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = cfgmod.load(f)
        assert cfg.dataset.direct_model.file and cfg.qc.mute_curve, f
    assert yaml.safe_load((ROOT / "profiles" / "marmousi_ii.yaml").read_text())["dataset"]


def test_chain_and_variant_wiring():
    cfg = cfgmod.from_dict({"datamatrix": {"input": "regrid"}})
    steps = chain(cfg)
    assert steps == ["ingest", "direct", "nearoffset", "regrid", "datamatrix", "operator",
                     "predict", "adapt", "qc"]
    v = with_variant(cfg, "t", steps[2:])
    assert v.regrid.input == "nearoffset@t" and v.datamatrix.input == "regrid@t"
    assert v.nearoffset.input == "direct"          # direct not in the variant range
    assert v.predict.operator == "operator@t" and v.adapt.target == "direct"
    assert v.qc.compare == ["adapt@t"]


def test_init_config_from_su(tmp_path, small_survey, capsys):
    s = small_survey
    out = tmp_path / "gen.yaml"
    assert main(["init-config", "--fs", str(s["dir"] / "fs.su"), "--gh", str(s["dir"] / "gh.su"),
                 "--direct-model", str(s["dir"] / "shotwat.rsf"), "--name", "gen",
                 "--out", str(out)]) == 0
    text = out.read_text()
    assert "6 shots x 8 channels" in text and "offsets 150-325 m" in text
    cfg = cfgmod.load(out)
    assert cfg.run.name == "gen" and cfg.nearoffset.method == "parabolic_radon"
    assert cfg.dataset.direct_model.file.endswith("shotwat.rsf")
    assert cfg.data.datasets["fs"] == "fs.su" and cfg.data.dir == str(s["dir"].resolve())
    # every Config section is present in the template
    raw = yaml.safe_load(text)
    assert set(cfgmod.Config().to_dict()) <= set(raw)
    assert main(["init-config", "--fs", str(s["dir"] / "fs.su"), "--name", "gen",
                 "--out", str(out)]) == 1                    # exists, no --force


def test_cli_run_chain_with_variant_and_set(tmp_path, layer_survey):
    cfg = layer_cfg(tmp_path / "runs", layer_survey, qc={"figures": False})
    p = tmp_path / "run.yaml"
    cfgmod.dump(cfg, p)
    assert main(["run", "--config", str(p)]) == 0
    assert main(["run", "--config", str(p), "--from", "operator", "--variant", "vert",
                 "--set", "operator.angles=vertical",
                 "--set", "adapt.chain.0.params.win_x=16"]) == 0
    names = existing_stages(cfg)
    for st in ("operator@vert", "predict@vert", "adapt@vert", "qc@vert"):
        assert st in names
    assert "datamatrix@vert" not in names
    up = StageReader(cfg, "predict@vert").provenance["upstream"]
    assert set(up) == {"datamatrix", "operator@vert", "ingest"}
    assert StageReader(cfg, "operator@vert").json("operator.json")["angles"] == "vertical"
    assert StageReader(cfg, "adapt@vert").json("chain.json")[0]["params"]["win_x"] == 16
    assert main(["status", "--config", str(p)]) == 0
    assert main(["run", "--config", str(p), "--from", "regrid"]) == 1   # not in this chain
