"""Minimal Madagascar RSF reader/writer (regular float arrays only).

An RSF header is a text history of ``key=value`` pairs; later assignments
override earlier ones. ``in=`` points to the binary file, or is ``stdin`` when
the binary is appended to the header after the separator ``\\x0c\\x0c\\x04``.
Axis 1 is the fastest, so an ``n1 x n2`` dataset is returned as ``[n2, n1]``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

SEP = b"\x0c\x0c\x04"
_FORMATS = {"native_float": "=f4", "xdr_float": ">f4", "ascii_float": None,
            "native_int": "=i4", "xdr_int": ">i4"}
_KV = re.compile(r'(\w+)=("[^"]*"|\S*)')


def parse_header(text: str) -> dict[str, str]:
    params: dict[str, str] = {}
    for line in text.splitlines():
        for key, val in _KV.findall(line):
            if val.startswith('"'):
                val = val[1:-1]
            params[key] = val
    return params


def read_rsf(path) -> tuple[np.ndarray, dict]:
    """Return (array [n_k, ..., n2, n1], axes dict with n/o/d/label/unit per axis)."""
    path = Path(path)
    blob = path.read_bytes()
    head, sep, tail = blob.partition(SEP)
    params = parse_header(head.decode("latin-1"))
    fmt = params.get("data_format", "native_float")
    dtype = _FORMATS.get(fmt)
    if dtype is None:
        raise ValueError(f"unsupported data_format {fmt}")
    dims = []
    k = 1
    while f"n{k}" in params:
        dims.append(int(params[f"n{k}"]))
        k += 1
    count = int(np.prod(dims))
    src = params.get("in", "stdin")
    if src == "stdin":
        if not sep:
            raise ValueError(f"{path}: in=stdin but no embedded binary")
        arr = np.frombuffer(tail, dtype=dtype, count=count)
    else:
        bin_path = Path(src)
        if not bin_path.is_absolute():
            bin_path = path.parent / bin_path
        arr = np.fromfile(bin_path, dtype=dtype, count=count)
        if arr.size != count:
            raise ValueError(f"{bin_path}: expected {count} values, got {arr.size}")
    axes = {}
    for i in range(1, len(dims) + 1):
        axes[i] = {"n": dims[i - 1],
                   "o": float(params.get(f"o{i}", 0.0)),
                   "d": float(params.get(f"d{i}", 1.0)),
                   "label": params.get(f"label{i}", ""),
                   "unit": params.get(f"unit{i}", "")}
    return arr.astype(np.float32).reshape(dims[::-1]), {"axes": axes, "params": params,
                                                         "binary": src}


def write_rsf(path, data: np.ndarray, axes: list[dict] | None = None,
              embed: bool = False) -> None:
    """Write ``data`` (C-order, last axis = axis 1) as native_float RSF."""
    path = Path(path)
    data = np.ascontiguousarray(data, dtype="=f4")
    dims = data.shape[::-1]
    lines = []
    for i, n in enumerate(dims, start=1):
        ax = axes[i - 1] if axes else {}
        lines.append(f"n{i}={n} o{i}={ax.get('o', 0.0)} d{i}={ax.get('d', 1.0)}")
    lines.append('data_format="native_float" esize=4')
    if embed:
        lines.append('in="stdin"')
        path.write_bytes(("\n".join(lines) + "\n").encode() + SEP + data.tobytes())
    else:
        bin_path = path.with_name(path.name + "@")
        data.tofile(bin_path)
        lines.append(f'in="{bin_path.resolve()}"')
        path.write_text("\n".join(lines) + "\n")
