"""N-term SRME series (docs/THEORY.md section 7), streamed over frequency blocks.

    M^(N) = sum_{n=1}^{N} (-1)^(n+1) M_n,   M_n = P (A P)^n = M_{n-1} A P,  M_0 = P

Each term is cut to the record length in time before it becomes the left factor of the
next one (a product of n+1 records is up to (n+1) records long and would wrap around
the zero padding; everything is causal and only t < ns is output, so the cut is exact
for t < ns). The same partial sums are produced by the iteration
P0 <- P - P0 A P from P0 = P (tested).

Memory does not grow with N: per frequency block the engine holds P, the previous term
and the new term; terms live in disk temporaries read and written through short-lived
mappings (one block or one column chunk at a time), so resident memory stays at one
block plus one chunk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import spectral
from . import srme


class ArrayStore:
    """Block access to an [nf, ...] array: in memory, or a .npy file mapped only for
    the duration of each read or write (resident pages released after every access)."""

    def __init__(self, data=None, path: str | Path | None = None, shape=None,
                 dtype=np.complex64):
        self.mem = data
        self.path = Path(path) if path is not None else None
        if self.mem is None and shape is not None:
            np.lib.format.open_memmap(self.path, mode="w+", dtype=dtype, shape=tuple(shape))
        self.shape = tuple(self.mem.shape) if self.mem is not None else \
            tuple(np.load(self.path, mmap_mode="r").shape)

    def read(self, sl) -> np.ndarray:
        if self.mem is not None:
            return np.array(self.mem[sl])
        mm = np.load(self.path, mmap_mode="r")
        out = np.array(mm[sl])
        del mm
        return out

    def write(self, sl, arr) -> None:
        if self.mem is not None:
            self.mem[sl] = arr
            return
        mm = np.load(self.path, mmap_mode="r+")
        mm[sl] = arr
        mm.flush()
        del mm

    def window_time(self, nfft: int, bins, ns: int, chunk: int = 20000) -> None:
        """In place: keep the first ``ns`` time samples of every trace (column)."""
        if self.mem is not None:
            srme.window_time(self.mem, nfft, bins, ns, chunk)
            return
        nf = self.shape[0]
        ncol = int(np.prod(self.shape[1:]))
        for c0 in range(0, ncol, chunk):
            mm = np.load(self.path, mmap_mode="r+")
            Z2 = mm.reshape(nf, -1)
            X = np.array(Z2[:, c0:c0 + chunk]).T
            x = spectral.to_time(X, nfft, ns, bins)
            Z2[:, c0:c0 + chunk] = spectral.to_freq(x, nfft, bins).T
            mm.flush()
            del mm, Z2


def partial_sum_signs(n_terms: int) -> list[int]:
    return [(-1) ** (n + 1) for n in range(1, n_terms + 1)]


def run(P: ArrayStore, A, inner: srme.Inner, n_terms: int, on_term, *, nfft: int, bins,
        ns: int, freq_block: int = 16, work_dir: Path | None = None) -> None:
    """Compute M_1 .. M_N block by block; ``on_term(n, sl, T_block)`` receives every term
    block (complex128, before the time cut, as for the one-pass prediction). Terms 1..N-1
    are cut to the record length and stored (on disk under ``work_dir`` or in memory)
    to become the next left factor."""
    nf = P.shape[0]
    prev = None
    tmp = []
    try:
        for n in range(1, n_terms + 1):
            keep = n < n_terms
            if keep:
                if work_dir is None:
                    cur = ArrayStore(np.zeros(P.shape, np.complex64))
                else:
                    path = Path(work_dir) / f"_term{n}.tmp.npy"
                    tmp.append(path)
                    cur = ArrayStore(path=path, shape=P.shape)
            for f0 in range(0, nf, freq_block):
                sl = slice(f0, f0 + freq_block)
                Lb = None if prev is None else prev.read(sl)
                Tb = srme.predict_block(P.read(sl), A[sl], inner, Lb)
                on_term(n, sl, Tb)
                if keep:
                    cur.write(sl, Tb.astype(np.complex64))
            if keep:
                cur.window_time(nfft, bins, ns)
                if prev is not None and prev.path is not None:
                    prev.path.unlink(missing_ok=True)
                prev = cur
    finally:
        for p in tmp:
            Path(p).unlink(missing_ok=True)


def edge_weights(x: np.ndarray, x_first: float, x_last: float, length: float, value: float) -> np.ndarray:
    """1 in the line centre, cosine taper to ``value`` at each line end over ``length`` m
    (weight on the output contributions of terms k >= 3, ``series_edge_damping``)."""
    d = np.minimum(np.asarray(x, float) - x_first, x_last - np.asarray(x, float))
    r = np.clip(d / max(length, 1e-9), 0.0, 1.0)
    return value + (1.0 - value) * (0.5 - 0.5 * np.cos(np.pi * r))
