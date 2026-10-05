import numpy as np
import pytest

from srme import geometry as geo
from srme.io import su
from srme.testing import synth


def _hdr(**kw):
    return synth.streamer_headers(**{"nshot": 6, "nchan": 8, "ns": 16, **kw})


def test_clean_geometry_passes():
    h = _hdr()
    g, t, rep = geo.validate(h, cdp_divisor=25)
    assert rep.ok and not rep.issues, rep.to_markdown()
    assert g.dx == 25 and g.nshot == 6 and g.nchan == 8
    assert g.cable_side == -1
    assert g.shot_x[0] == 4000 and g.offsets[0] == 150 and g.offsets[-1] == 150 + 7 * 25
    assert g.grid_origin == 4000 - 325 and g.src_depth == 7.5 and g.rec_depth == 7.5
    assert g.ngrid == (4125 - 3675) // 25 + 1
    assert g.dt == 0.004 and g.ns == 16
    assert np.all(t["ishot"] == np.repeat(np.arange(6), 8))
    assert np.all(t["ichan"] == np.tile(np.arange(8), 6))


def test_campaign_geometry_summary():
    """Full-size header geometry (no data): matches the expected surange."""
    h = synth.streamer_headers(nshot=400, nchan=114, ns=876)
    g, t, rep = geo.validate(h, cdp_divisor=25)
    assert rep.ok
    s = rep.summary
    assert s["traces"] == 45600 and s["grid_nodes"] == 519
    assert s["gx_range_m"] == [1025, 13825] and s["sx_range_m"] == [4000, 13975]
    assert s["cdp_range"] == [201, 1112] and s["offset_range_m"] == [150, 2975]
    assert g.grid_origin == 1025


def test_missing_trace_flagged_and_mapped():
    h = _hdr()
    drop = 13                                    # shot 1, channel 5
    h = np.delete(h, drop)
    g, t, rep = geo.validate(h)
    assert rep.ok and "missing_trace" in rep.codes(geo.WARNING)
    issue = next(i for i in rep.issues if i.code == "missing_trace")
    assert issue.count == 1 and issue.examples[0] == (4025.0, 150 + 5 * 25)
    _, _, rep2 = geo.validate(h, allow_missing=False)
    assert "missing_trace" in rep2.codes(geo.ERROR)


def test_missing_shot_reported_as_irregular_spacing():
    h = _hdr()
    h = h[h["fldr"] != 3]
    g, _, rep = geo.validate(h)
    assert "irregular_shot_spacing" in rep.codes(geo.WARNING)
    assert g.nshot == 5


def test_duplicate_trace_detected():
    h = _hdr()
    h = np.concatenate([h, h[10:12]])
    g, _, rep = geo.validate(h)
    assert g is None and "duplicate_trace" in rep.codes(geo.ERROR)
    assert next(i for i in rep.issues if i.code == "duplicate_trace").count == 2


def test_wrong_spacing_detected():
    h = _hdr()
    # move one shot (and its receivers) by 10 m: off the 25 m grid
    m = h["fldr"] == 4
    h["sx"][m] += 10
    h["gx"][m] += 10
    g, _, rep = geo.validate(h)
    assert g is None and "off_grid" in rep.codes(geo.ERROR)


def test_wrong_receiver_spacing_detected():
    h = _hdr()
    m = (h["fldr"] == 2) & (h["tracf"] == 4)
    h["gx"][m] -= 5
    h["offset"][m] += 5
    _, _, rep = geo.validate(h)
    assert {"off_grid", "offset_off_grid"} <= rep.codes(geo.ERROR)


def test_offset_inconsistency_detected():
    h = _hdr()
    h["offset"][7] += 25
    _, _, rep = geo.validate(h)
    assert "offset_mismatch" in rep.codes(geo.ERROR)


def test_unsorted_is_warning_and_indexing_is_order_free():
    h = _hdr()
    perm = np.random.default_rng(0).permutation(len(h))
    g0, t0, _ = geo.validate(h)
    g1, t1, rep = geo.validate(h[perm])
    assert rep.ok and "unsorted" in rep.codes(geo.WARNING)
    assert np.array_equal(t1["ishot"], t0["ishot"][perm])
    assert np.array_equal(t1["ichan"], t0["ichan"][perm])


def test_cdp_mismatch_warning():
    h = _hdr()
    h["cdp"][3] += 1
    _, _, rep = geo.validate(h, cdp_divisor=25)
    assert "cdp_mismatch" in rep.codes(geo.WARNING)


def test_split_spread_rejected():
    h = _hdr()
    h["gx"][0] = h["sx"][0] + h["offset"][0]
    _, _, rep = geo.validate(h)
    assert "split_spread" in rep.codes(geo.ERROR)


def test_variable_sampling_rejected():
    h = _hdr()
    h["dt"][5] = 2000
    _, _, rep = geo.validate(h)
    assert "variable_sampling" in rep.codes(geo.ERROR)


def test_scalco_handled():
    h = _hdr(scalco=-100)
    assert h["sx"][0] == 400000
    g, _, rep = geo.validate(h)
    assert rep.ok and g.shot_x[0] == 4000 and g.dx == 25


def test_compare_geometry():
    h = _hdr()
    t = geo.build_table(h)
    t2 = t.copy()
    t2["gx"][4] += 25
    assert geo.compare_geometry(t, t, "gh") == []
    assert [i.code for i in geo.compare_geometry(t, t2, "gh")] == ["gh_gx_differs"]


def test_cube_to_traces_inverts_fill():
    h = _hdr()
    perm = np.random.default_rng(1).permutation(len(h))
    h = h[perm]
    g, t, _ = geo.validate(h)
    data = np.random.default_rng(2).standard_normal((len(h), 16)).astype(np.float32)
    tm = np.full((g.nshot, g.nchan), -1)
    tm[t["ishot"], t["ichan"]] = np.arange(len(t))
    cube = np.zeros((g.nshot, g.nchan, 16), np.float32)
    cube[t["ishot"], t["ichan"]] = data
    assert np.array_equal(geo.cube_to_traces(cube, tm, len(h)), data)


def test_geometry_dict_roundtrip():
    g, _, _ = geo.validate(_hdr())
    g2 = geo.Geometry.from_dict(g.to_dict())
    assert g2.to_dict() == g.to_dict()
    assert g2.grid_index(g.shot_x).tolist() == list(range(13, 19))


def test_report_markdown():
    h = np.delete(_hdr(), 3)
    _, _, rep = geo.validate(h)
    md = rep.to_markdown()
    assert "missing_trace" in md and "OK" in md
    assert su.HDR_BYTES == 240
