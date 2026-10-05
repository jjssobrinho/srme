"""Seismic Unix (SU) trace I/O in pure numpy.

An SU file is a sequence of traces, each a 240-byte header followed by ``ns``
float32 samples, with no file header. Byte order is that of the machine that
wrote it ("native"); we auto-detect it from the ``ns`` field and the file size.

Header map
----------
Byte offsets are 0-based (the SEG-Y standard numbers them from 1). Types:
``i4`` int32, ``i2`` int16, ``u2`` uint16 (SU stores ``ns`` and ``dt`` as
unsigned short), ``f4`` float32 (SU extension block, bytes 180-211).

====  ========  ====  =======================================================
byte  name      type  meaning
====  ========  ====  =======================================================
0     tracl     i4    trace sequence number within line
4     tracr     i4    trace sequence number within reel
8     fldr      i4    field record number (shot number)
12    tracf     i4    trace number within field record (channel)
16    ep        i4    energy source point number
20    cdp       i4    CDP ensemble number
24    cdpt      i4    trace number within CDP ensemble
28    trid      i2    trace identification code
30    nvs       i2    number of vertically summed traces
32    nhs       i2    number of horizontally summed traces
34    duse      i2    data use (1 production, 2 test)
36    offset    i4    source-receiver distance (NOT scaled by scalco)
40    gelev     i4    receiver group elevation        (scaled by scalel)
44    selev     i4    source surface elevation        (scaled by scalel)
48    sdepth    i4    source depth below surface      (scaled by scalel)
52    gdel      i4    datum elevation at receiver     (scaled by scalel)
56    sdel      i4    datum elevation at source       (scaled by scalel)
60    swdep     i4    water depth at source           (scaled by scalel)
64    gwdep     i4    water depth at receiver         (scaled by scalel)
68    scalel    i2    scaler for the 7 elevation/depth fields above
70    scalco    i2    scaler for sx, sy, gx, gy
72    sx        i4    source x coordinate             (scaled by scalco)
76    sy        i4    source y coordinate             (scaled by scalco)
80    gx        i4    receiver x coordinate           (scaled by scalco)
84    gy        i4    receiver y coordinate           (scaled by scalco)
88    counit    i2    coordinate units
90    wevel     i2    weathering velocity
92    swevel    i2    subweathering velocity
94    sut       i2    uphole time at source (ms)
96    gut       i2    uphole time at receiver (ms)
98    sstat     i2    source static (ms)
100   gstat     i2    receiver static (ms)
102   tstat     i2    total static (ms)
104   laga      i2    lag time A (ms)
106   lagb      i2    lag time B (ms)
108   delrt     i2    delay recording time (ms) = time of first sample
110   muts      i2    mute time start (ms)
112   mute      i2    mute time end (ms)
114   ns        u2    number of samples in this trace
116   dt        u2    sample interval (microseconds)
118   gain      i2    gain type
120   igc       i2    instrument gain constant
122   igi       i2    instrument early gain
124   corr      i2    correlated (1 no, 2 yes)
126   sfs       i2    sweep frequency at start
128   sfe       i2    sweep frequency at end
130   slen      i2    sweep length (ms)
132   styp      i2    sweep type
134   stas      i2    sweep taper length at start (ms)
136   stae      i2    sweep taper length at end (ms)
138   tatyp     i2    taper type
140   afilf     i2    alias filter frequency
142   afils     i2    alias filter slope
144   nofilf    i2    notch filter frequency
146   nofils    i2    notch filter slope
148   lcf       i2    low cut frequency
150   hcf       i2    high cut frequency
152   lcs       i2    low cut slope
154   hcs       i2    high cut slope
156   year      i2    year
158   day       i2    day of year
160   hour      i2    hour
162   minute    i2    minute
164   sec       i2    second
166   timbas    i2    time basis code
168   trwf      i2    trace weighting factor
170   grnors    i2    geophone group number of roll switch position one
172   grnofr    i2    geophone group number of first trace of original record
174   grnlof    i2    geophone group number of last trace of original record
176   gaps      i2    gap size
178   otrav     i2    overtravel taper code
180   d1        f4    SU: sample spacing, axis 1
184   f1        f4    SU: first sample, axis 1
188   d2        f4    SU: sample spacing, axis 2
192   f2        f4    SU: first sample, axis 2
196   ungpow    f4    SU: negative of power used for dynamic range compression
200   unscale   f4    SU: reciprocal of scaling factor to normalize range
204   ntr       i4    SU: number of traces
208   mark      i2    SU: mark selected traces
210   shortpad  i2    SU: alignment padding
212   unass     i2x14 SU: unassigned (28 bytes)
====  ========  ====  =======================================================

Round-trip policy: headers are kept as raw 240-byte records (``uint8[ntr, 240]``
in the file's byte order). Writing re-emits those bytes untouched, so header
round trips are bit-exact by construction; decoding is a view on top.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HDR_BYTES = 240

# (name, byte offset, numpy type code without byte order)
HEADER_FIELDS: list[tuple[str, int, str]] = [
    ("tracl", 0, "i4"), ("tracr", 4, "i4"), ("fldr", 8, "i4"), ("tracf", 12, "i4"),
    ("ep", 16, "i4"), ("cdp", 20, "i4"), ("cdpt", 24, "i4"),
    ("trid", 28, "i2"), ("nvs", 30, "i2"), ("nhs", 32, "i2"), ("duse", 34, "i2"),
    ("offset", 36, "i4"), ("gelev", 40, "i4"), ("selev", 44, "i4"), ("sdepth", 48, "i4"),
    ("gdel", 52, "i4"), ("sdel", 56, "i4"), ("swdep", 60, "i4"), ("gwdep", 64, "i4"),
    ("scalel", 68, "i2"), ("scalco", 70, "i2"),
    ("sx", 72, "i4"), ("sy", 76, "i4"), ("gx", 80, "i4"), ("gy", 84, "i4"),
    ("counit", 88, "i2"), ("wevel", 90, "i2"), ("swevel", 92, "i2"), ("sut", 94, "i2"),
    ("gut", 96, "i2"), ("sstat", 98, "i2"), ("gstat", 100, "i2"), ("tstat", 102, "i2"),
    ("laga", 104, "i2"), ("lagb", 106, "i2"), ("delrt", 108, "i2"), ("muts", 110, "i2"),
    ("mute", 112, "i2"), ("ns", 114, "u2"), ("dt", 116, "u2"), ("gain", 118, "i2"),
    ("igc", 120, "i2"), ("igi", 122, "i2"), ("corr", 124, "i2"), ("sfs", 126, "i2"),
    ("sfe", 128, "i2"), ("slen", 130, "i2"), ("styp", 132, "i2"), ("stas", 134, "i2"),
    ("stae", 136, "i2"), ("tatyp", 138, "i2"), ("afilf", 140, "i2"), ("afils", 142, "i2"),
    ("nofilf", 144, "i2"), ("nofils", 146, "i2"), ("lcf", 148, "i2"), ("hcf", 150, "i2"),
    ("lcs", 152, "i2"), ("hcs", 154, "i2"), ("year", 156, "i2"), ("day", 158, "i2"),
    ("hour", 160, "i2"), ("minute", 162, "i2"), ("sec", 164, "i2"), ("timbas", 166, "i2"),
    ("trwf", 168, "i2"), ("grnors", 170, "i2"), ("grnofr", 172, "i2"), ("grnlof", 174, "i2"),
    ("gaps", 176, "i2"), ("otrav", 178, "i2"),
    ("d1", 180, "f4"), ("f1", 184, "f4"), ("d2", 188, "f4"), ("f2", 192, "f4"),
    ("ungpow", 196, "f4"), ("unscale", 200, "f4"), ("ntr", 204, "i4"),
    ("mark", 208, "i2"), ("shortpad", 210, "i2"),
] + [(f"unass{i}", 212 + 2 * i, "i2") for i in range(14)]

FIELD_NAMES = [f[0] for f in HEADER_FIELDS]

COORD_FIELDS = ("sx", "sy", "gx", "gy")
ELEV_FIELDS = ("gelev", "selev", "sdepth", "gdel", "sdel", "swdep", "gwdep")


def header_dtype(byteorder: str) -> np.dtype:
    """Structured dtype covering exactly 240 bytes. ``byteorder`` is '<' or '>'."""
    return np.dtype({
        "names": FIELD_NAMES,
        "formats": [byteorder + t for _, _, t in HEADER_FIELDS],
        "offsets": [o for _, o, _ in HEADER_FIELDS],
        "itemsize": HDR_BYTES,
    })


def _check_map() -> None:
    covered = np.zeros(HDR_BYTES, dtype=int)
    for _, o, t in HEADER_FIELDS:
        covered[o:o + int(t[1])] += 1
    assert np.all(covered == 1), "SU header map must tile 240 bytes exactly"


_check_map()


def scale_factor(scaler) -> np.ndarray:
    """SEG-Y scaler convention: >0 multiply, <0 divide by |s|, 0 means 1."""
    s = np.asarray(scaler, dtype=np.float64)
    return np.where(s > 0, s, np.where(s < 0, -1.0 / np.where(s == 0, 1, s), 1.0))


def apply_scalers(hdr: np.ndarray) -> dict[str, np.ndarray]:
    """Physical (float64) coordinates/elevations from decoded headers."""
    out: dict[str, np.ndarray] = {}
    fc = scale_factor(hdr["scalco"])
    fe = scale_factor(hdr["scalel"])
    for k in COORD_FIELDS:
        out[k] = hdr[k].astype(np.float64) * fc
    for k in ELEV_FIELDS:
        out[k] = hdr[k].astype(np.float64) * fe
    return out


def encode_scaled(values, scaler: int) -> np.ndarray:
    """Inverse of :func:`apply_scalers` for one field: physical -> stored int32."""
    f = float(scale_factor(scaler))
    stored = np.rint(np.asarray(values, dtype=np.float64) / f)
    if np.any(np.abs(stored * f - np.asarray(values)) > 1e-6 * max(1.0, abs(f))):
        raise ValueError(f"values not representable with scaler {scaler}")
    return stored.astype(np.int32)


@dataclass
class SUFile:
    """Lazy view on an SU file (memory-mapped)."""

    path: Path
    byteorder: str
    ns: int
    ntr: int

    @property
    def trace_bytes(self) -> int:
        return HDR_BYTES + 4 * self.ns

    def _record_dtype(self) -> np.dtype:
        return np.dtype([("hdr", np.uint8, (HDR_BYTES,)),
                         ("data", self.byteorder + "f4", (self.ns,))])

    def memmap(self) -> np.memmap:
        return np.memmap(self.path, dtype=self._record_dtype(), mode="r",
                         shape=(self.ntr,))

    def raw_headers(self, sel=slice(None)) -> np.ndarray:
        """Raw header bytes, ``uint8[n, 240]`` (copied into memory)."""
        return np.ascontiguousarray(self.memmap()["hdr"][sel])

    def headers(self, sel=slice(None)) -> np.ndarray:
        return decode_headers(self.raw_headers(sel), self.byteorder)

    def data(self, sel=slice(None)) -> np.ndarray:
        """Trace samples as native float32 ``[n, ns]`` (copied into memory)."""
        return self.memmap()["data"][sel].astype(np.float32)


def decode_headers(raw: np.ndarray, byteorder: str) -> np.ndarray:
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    if raw.ndim != 2 or raw.shape[1] != HDR_BYTES:
        raise ValueError("raw headers must be uint8[n, 240]")
    return raw.view(header_dtype(byteorder)).reshape(-1)


def encode_headers(hdr: np.ndarray, byteorder: str) -> np.ndarray:
    """Structured headers -> raw ``uint8[n, 240]`` in the requested byte order."""
    out = np.zeros(len(hdr), dtype=header_dtype(byteorder))
    for name in FIELD_NAMES:
        out[name] = hdr[name]
    return out.view(np.uint8).reshape(len(hdr), HDR_BYTES)


def empty_headers(n: int) -> np.ndarray:
    """Zeroed native-order structured headers, convenient for building files."""
    return np.zeros(n, dtype=header_dtype("<" if np.little_endian else ">"))


def detect(path: str | os.PathLike) -> SUFile:
    """Open an SU file, detecting byte order from ``ns`` and the file size."""
    path = Path(path)
    size = path.stat().st_size
    if size < HDR_BYTES:
        raise ValueError(f"{path}: too small for an SU trace")
    with open(path, "rb") as fh:
        head = fh.read(HDR_BYTES)
    candidates = []
    for bo in ("<", ">"):
        ns = int(np.frombuffer(head[114:116], dtype=bo + "u2")[0])
        tb = HDR_BYTES + 4 * ns
        if ns > 0 and size % tb == 0:
            candidates.append((bo, ns, size // tb))
    if not candidates:
        raise ValueError(f"{path}: cannot infer byte order/ns (size {size})")
    if len(candidates) > 1:
        # Ambiguous only for pathological ns; prefer the one whose dt is sane.
        def dt_ok(bo):
            dt = int(np.frombuffer(head[116:118], dtype=bo + "u2")[0])
            return 0 < dt < 100000
        candidates = [c for c in candidates if dt_ok(c[0])] or candidates
    bo, ns, ntr = candidates[0]
    return SUFile(path=path, byteorder=bo, ns=ns, ntr=int(ntr))


def read_su(path, sel=slice(None)) -> tuple[np.ndarray, np.ndarray, SUFile]:
    """Read (raw_headers uint8[n,240], data float32[n,ns], SUFile)."""
    f = detect(path)
    mm = f.memmap()[sel]
    return np.ascontiguousarray(mm["hdr"]), mm["data"].astype(np.float32), f


def read_headers(path, ntr: int | None = None) -> tuple[np.ndarray, SUFile]:
    """Decode headers of the first ``ntr`` traces only (cheap, like surange)."""
    f = detect(path)
    n = f.ntr if ntr is None else min(ntr, f.ntr)
    return f.headers(slice(0, n)), f


def write_su(path, raw_headers: np.ndarray, data: np.ndarray, byteorder: str = "<",
             header_byteorder: str | None = None) -> None:
    """Write traces. ``raw_headers`` must be in ``header_byteorder`` (default: same
    as ``byteorder``); they are converted if the orders differ. ``ns``/``dt`` in the
    headers are not modified, but ``ns`` must match ``data.shape[1]``."""
    raw_headers = np.ascontiguousarray(raw_headers, dtype=np.uint8)
    data = np.asarray(data)
    if data.ndim != 2 or raw_headers.shape != (data.shape[0], HDR_BYTES):
        raise ValueError("need raw_headers uint8[n,240] and data[n,ns]")
    hbo = header_byteorder or byteorder
    if hbo != byteorder:
        raw_headers = encode_headers(decode_headers(raw_headers, hbo), byteorder)
    ns_hdr = decode_headers(raw_headers, byteorder)["ns"]
    if np.any(ns_hdr != data.shape[1]):
        raise ValueError("header ns does not match data length")
    rec = np.empty(data.shape[0], dtype=[("hdr", np.uint8, (HDR_BYTES,)),
                                         ("data", byteorder + "f4", (data.shape[1],))])
    rec["hdr"] = raw_headers
    rec["data"] = data
    tmp = Path(str(path) + ".partial")
    rec.tofile(tmp)
    os.replace(tmp, path)


def surange(hdr: np.ndarray) -> dict[str, tuple]:
    """Min/max of every non-constant-zero header field (like SU's surange)."""
    out = {}
    for name in FIELD_NAMES:
        v = hdr[name]
        if np.any(v != 0):
            out[name] = (v.min().item(), v.max().item())
    return out
