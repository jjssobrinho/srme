import numpy as np
import pytest

from srme.io import rsf


@pytest.mark.parametrize("embed", [False, True])
def test_rsf_roundtrip(tmp_path, rng, embed):
    a = rng.standard_normal((5, 7)).astype(np.float32)   # n2=5, n1=7
    rsf.write_rsf(tmp_path / "a.rsf", a, axes=[{"d": 0.004}, {"o": 1, "d": 1}], embed=embed)
    b, info = rsf.read_rsf(tmp_path / "a.rsf")
    assert np.array_equal(a, b)
    assert info["axes"][1]["n"] == 7 and info["axes"][1]["d"] == 0.004
    assert info["axes"][2]["n"] == 5 and info["axes"][2]["o"] == 1


def test_history_last_value_wins(tmp_path):
    """Madagascar headers accumulate history; the last in=/n1= is authoritative."""
    a = np.arange(6, dtype=np.float32)
    binp = tmp_path / "data.rsf@"
    a.tofile(binp)
    (tmp_path / "h.rsf").write_text(
        'sfspike\n\tn1=100 in="stdout"\n\tin="stdin"\n'
        f'sfput\n\tn1=3 n2=2 label1="t"\n\tin="{binp}"\n\tunit1=s\n')
    b, info = rsf.read_rsf(tmp_path / "h.rsf")
    assert b.shape == (2, 3) and np.array_equal(b.ravel(), a)
    assert info["axes"][1]["label"] == "t"
