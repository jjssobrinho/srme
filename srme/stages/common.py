"""Helpers shared by stages."""

from __future__ import annotations

import numpy as np

from .. import geometry as geo
from ..io import su
from ..store import StageReader, StageWriter


def write_su_product(w: StageWriter, filename: str, cube: np.ndarray,
                     ingest: StageReader, dataset: str = "fs") -> None:
    """Write a [shot, channel, time] cube in the original trace order with the
    original (bit-exact) headers of ``dataset``. Missing input traces are not written
    because they have no header."""
    tm = np.asarray(ingest.array("trace_map"))
    raw = np.asarray(ingest.array(f"headers_{dataset}"))
    bo = ingest.meta(f"headers_{dataset}")["byteorder"]
    traces = geo.cube_to_traces(np.asarray(cube), tm, len(raw))
    su.write_su(w.path(filename), raw, traces, byteorder=bo)


def time_window_weights(nt: int, dt: float, tmin: float, taper: float = 0.08,
                        t0: float = 0.0) -> np.ndarray:
    t = t0 + dt * np.arange(nt)
    x = np.clip((t - (tmin - taper)) / max(taper, 1e-12), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * x)
