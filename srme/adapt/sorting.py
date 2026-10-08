"""Gather domains for the adaptive steps: sort a [shot, channel, time] cube into
gathers and back.

* ``shot``: one gather per shot, traces ordered by channel;
* ``common_offset`` (alias ``offset``): one gather per channel, traces ordered by shot;
* ``common_receiver``: one gather per receiver position gx = sx + cable_side * |h|,
  traces ordered by shot x. The fold varies along the line (low at the ends).

Each gather is a pair of index arrays (shot, channel) of its traces, so sorting
is ``cube[ishot, ichan]`` and unsorting ``out[ishot, ichan] = gather``: every
cube trace belongs to exactly one gather, so the round trip is exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DOMAINS = ("shot", "common_offset", "common_receiver")
ALIASES = {"offset": "common_offset", "receiver": "common_receiver"}


def canonical(domain: str) -> str:
    d = ALIASES.get(domain, domain)
    if d not in DOMAINS:
        raise ValueError(f"unknown gather domain '{domain}' (use {'|'.join(DOMAINS)})")
    return d


@dataclass
class Gather:
    key: tuple                 # e.g. ("shot", fldr), ("channel", 12), ("gx", 1250.0)
    ishot: np.ndarray          # [ntr]
    ichan: np.ndarray          # [ntr]

    def take(self, cube) -> np.ndarray:
        """Traces of this gather from a [shot, channel, time] cube -> [ntr, nt]."""
        if len(np.unique(self.ishot)) == 1:                     # contiguous: cheap on memmaps
            return np.asarray(cube[self.ishot[0]])[self.ichan]
        if len(np.unique(self.ichan)) == 1:
            return np.asarray(cube[:, self.ichan[0]])[self.ishot]
        return np.stack([np.asarray(cube[s, c]) for s, c in zip(self.ishot, self.ichan)])

    def put(self, out: np.ndarray, gather: np.ndarray) -> None:
        out[self.ishot, self.ichan] = gather


def receiver_x(g) -> np.ndarray:
    """gx[shot, channel] (m)."""
    return g.shot_x[:, None] + g.cable_side * np.abs(g.offsets)[None, :]


def gathers(g, domain: str) -> list[Gather]:
    """Gathers of the cube described by geometry ``g`` in ``domain``."""
    d = canonical(domain)
    ns, nc = g.nshot, g.nchan
    if d == "shot":
        return [Gather(("shot", int(g.shot_fldr[s])), np.full(nc, s), np.arange(nc))
                for s in range(ns)]
    if d == "common_offset":
        return [Gather(("channel", c + 1), np.arange(ns), np.full(ns, c)) for c in range(nc)]
    gx = receiver_x(g)
    tol = max(1e-3, 1e-3 * float(g.dx))
    node = np.rint(gx / tol).astype(np.int64)
    out = []
    for n in np.unique(node):
        s, c = np.nonzero(node == n)
        o = np.argsort(g.shot_x[s], kind="stable")
        out.append(Gather(("gx", float(np.round(gx[s[0], c[0]], 6))), s[o], c[o]))
    return out


def trace_meta(g, gather: Gather) -> dict:
    """Per-trace offsets, source and receiver x of a gather."""
    gx = receiver_x(g)
    return {"offsets": np.asarray(g.offsets, float)[gather.ichan],
            "src_x": np.asarray(g.shot_x, float)[gather.ishot],
            "rec_x": gx[gather.ishot, gather.ichan]}
