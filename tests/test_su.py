import numpy as np
import pytest

from srme.io import su
from srme.testing import synth


def _random_headers(rng, n, ns):
    """Every header field filled with random values, including negatives."""
    h = su.empty_headers(n)
    for name, _, t in su.HEADER_FIELDS:
        if t == "f4":
            h[name] = rng.standard_normal(n).astype(np.float32)
        elif t == "u2":
            h[name] = rng.integers(0, 2**16, n)
        elif t == "i2":
            h[name] = rng.integers(-2**15, 2**15, n)
        else:
            h[name] = rng.integers(-2**31, 2**31, n)
    h["ns"] = ns
    h["dt"] = 4000
    return h


def test_header_map_tiles_240_bytes():
    assert su.header_dtype("<").itemsize == 240
    offs = {n: o for n, o, _ in su.HEADER_FIELDS}
    # spot-check against the SEG-Y/SU standard (1-based byte = offset + 1)
    assert offs["fldr"] == 8 and offs["offset"] == 36 and offs["scalco"] == 70
    assert offs["sx"] == 72 and offs["gx"] == 80 and offs["ns"] == 114
    assert offs["dt"] == 116 and offs["cdp"] == 20 and offs["scalel"] == 68


@pytest.mark.parametrize("byteorder", ["<", ">"])
def test_roundtrip_bit_exact(tmp_path, rng, byteorder):
    n, ns = 37, 51
    hdr = _random_headers(rng, n, ns)
    data = rng.standard_normal((n, ns)).astype(np.float32)
    # special float values must survive bit-exactly too
    data[0, :4] = [np.nan, np.inf, -0.0, np.float32(1e-45)]
    raw = su.encode_headers(hdr, byteorder)
    p = tmp_path / "a.su"
    su.write_su(p, raw, data, byteorder=byteorder)
    raw2, data2, f = su.read_su(p)
    assert f.byteorder == byteorder and f.ns == ns and f.ntr == n
    assert np.array_equal(raw2, raw)
    assert np.array_equal(data2.view(np.uint32), data.view(np.uint32))
    dec = su.decode_headers(raw2, f.byteorder)
    for name in su.FIELD_NAMES:
        assert np.array_equal(dec[name], hdr[name]), name
    # re-write what was read: file bytes identical
    p2 = tmp_path / "b.su"
    su.write_su(p2, raw2, data2, byteorder=f.byteorder)
    assert p.read_bytes() == p2.read_bytes()


def test_byteorder_conversion_preserves_values(tmp_path, rng):
    hdr = _random_headers(rng, 5, 10)
    data = rng.standard_normal((5, 10)).astype(np.float32)
    p = tmp_path / "be.su"
    su.write_su(p, su.encode_headers(hdr, "<"), data, byteorder=">", header_byteorder="<")
    raw, d, f = su.read_su(p)
    assert f.byteorder == ">"
    assert np.array_equal(d, data)
    dec = su.decode_headers(raw, ">")
    assert all(np.array_equal(dec[k], hdr[k]) for k in su.FIELD_NAMES)


def test_header_only_read(tmp_path):
    hdr = synth.streamer_headers(nshot=3, nchan=4, ns=16)
    synth.write(tmp_path / "x.su", hdr, synth.random_data(len(hdr), 16))
    h, f = su.read_headers(tmp_path / "x.su", ntr=5)
    assert len(h) == 5 and f.ntr == 12
    r = su.surange(h)
    assert r["tracf"] == (1, 4) and r["fldr"] == (1, 2)


def test_ns_mismatch_rejected(tmp_path):
    hdr = synth.streamer_headers(nshot=1, nchan=2, ns=16)
    with pytest.raises(ValueError):
        su.write_su(tmp_path / "x.su", su.encode_headers(hdr, "<"),
                    np.zeros((2, 15), np.float32))


@pytest.mark.parametrize("scaler,factor", [(1, 1.0), (0, 1.0), (10, 10.0),
                                           (-10, 0.1), (-100, 0.01), (1000, 1000.0)])
def test_scale_factor(scaler, factor):
    assert su.scale_factor(scaler) == pytest.approx(factor)


def test_scalers_applied_per_field():
    h = su.empty_headers(3)
    h["scalco"] = [1, -100, 10]
    h["scalel"] = [-10, -10, 1]
    h["sx"] = [4000, 400000, 400]
    h["gx"] = [3850, 385000, 385]
    h["sdepth"] = [75, 75, 7]
    h["gelev"] = [-75, -75, -7]
    h["offset"] = [150, 150, 150]
    p = su.apply_scalers(h)
    assert np.allclose(p["sx"], 4000) and np.allclose(p["gx"], 3850)
    assert np.allclose(p["sdepth"], [7.5, 7.5, 7.0])
    assert np.allclose(p["gelev"], [-7.5, -7.5, -7.0])
    # offset is not a scaled field
    assert "offset" not in p


def test_encode_scaled_roundtrip_and_rejects_unrepresentable():
    assert su.encode_scaled([7.5], -10)[0] == 75
    assert su.encode_scaled([4000.0], 1)[0] == 4000
    with pytest.raises(ValueError):
        su.encode_scaled([7.55], -10)


def test_campaign_like_headers_decode():
    h = synth.streamer_headers(nshot=2, nchan=114, ns=8)
    p = su.apply_scalers(h)
    assert p["sdepth"][0] == 7.5 and h["sdepth"][0] == 75 and h["gelev"][0] == -75
    assert h["offset"].min() == 150 and h["offset"].max() == 2975
    assert np.all(p["gx"] == p["sx"] - h["offset"])
    assert h["cdp"][0] == (4000 + 3850) // 25 == 314
