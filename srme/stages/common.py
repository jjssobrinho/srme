"""Helpers shared by the processing steps."""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from ..io import su
from ..store import StageReader, StageWriter


def out_name(step: str, variant: str | None) -> str:
    """Output stage name: ``step`` or ``step@variant``."""
    if variant:
        if "@" in variant or "/" in variant:
            raise ValueError("variant names cannot contain '@' or '/'")
        return f"{step}@{variant}"
    return step


def geometry(ingest: StageReader) -> geo.Geometry:
    return geo.Geometry.from_dict(ingest.json("geometry.json"))


def depths(cfg: cfgmod.Config, g: geo.Geometry) -> tuple[float, float]:
    """(source depth, receiver depth): dataset values if given, else headers."""
    ds = cfg.dataset
    return (ds.source_depth if ds.source_depth is not None else g.src_depth,
            ds.receiver_depth if ds.receiver_depth is not None else g.rec_depth)


# ---------------------------------------------------------------- gather sets
# A "gather set" is the contract between nearoffset/regrid and datamatrix:
#   gathers.npy  float32 [shot, offset_index, time] on a regular (shot, offset) grid
#   flags.npy    int8    [shot, offset_index] (0 missing, 1 measured, >= 2 estimated)
#   grid.json    dx (shot and offset step), grid_origin, ngrid, shot_grid (grid node of
#                each shot), orig_shot_index, offset_step, nfull_orig, cable_side, t0, dt

def save_gather_set(w: StageWriter, gathers, flags, grid: dict, legend: dict) -> None:
    w.save_array("gathers", np.asarray(gathers, np.float32),
                 {"axes": ["shot", "offset_index", "time"], "grid": "grid.json"})
    w.save_array("flags", np.asarray(flags, np.int8),
                 {"axes": ["shot", "offset_index"], "legend": legend})
    w.save_json("grid.json", grid)


def load_gather_set(r: StageReader):
    return r.array("gathers"), np.asarray(r.array("flags")), r.json("grid.json")


# ---------------------------------------------------------------- SU products
def write_su_product(w: StageWriter, filename: str, cube: np.ndarray,
                     ingest: StageReader, dataset: str = "fs") -> None:
    """Write a [shot, channel, time] cube in the original trace order with the
    original (bit-exact) headers of ``dataset``."""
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


# ---------------------------------------------------------------- QC mute
def qc_mute_curve(cfg: cfgmod.Config, g: geo.Geometry) -> list[list[float]] | None:
    """Explicit qc.mute_curve, or the first water-bottom multiple from
    dataset.water_depth (flat seafloor) minus qc.mute_lead, or None."""
    if cfg.qc.mute_curve is not None:
        return cfg.qc.mute_curve
    return wb_multiple_curve(cfg, g, cfg.qc.mute_lead)


def wb_multiple_curve(cfg: cfgmod.Config, g: geo.Geometry,
                      lead: float) -> list[list[float]] | None:
    """First water-bottom multiple (flat seafloor at dataset.water_depth) minus
    ``lead`` s, as [[offset, time], ...]; None without a water depth."""
    z = cfg.dataset.water_depth
    if z is None:
        return None
    v = cfg.dataset.water_velocity
    h = np.linspace(0.0, float(np.max(np.abs(g.offsets))), 12)
    t = np.sqrt((4 * z / v) ** 2 + (h / v) ** 2) - lead
    return [[float(a), float(b)] for a, b in zip(h, t)]


def find_upstream(cfg: cfgmod.Config, reader: StageReader, step: str,
                  allow_stale: bool = False) -> StageReader:
    """The nearest stage of type ``step`` in ``reader``'s provenance chain (or the
    reader itself), so a step finds e.g. the ingest its input was built from."""
    from ..store import step_of
    queue, seen = [reader.stage], set()
    while queue:
        name = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        r = reader if name == reader.stage else StageReader(cfg, name, allow_stale=allow_stale)
        if step_of(name) == step:
            return r
        queue.extend((r.provenance.get("upstream") or {}).keys())
    raise ValueError(f"no '{step}' stage upstream of '{reader.stage}'")
