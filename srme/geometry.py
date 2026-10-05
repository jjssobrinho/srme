"""Geometry table, grid inference, validation and cube indexing.

Cube convention: ``cube[ishot, ichan, it]``. The shot axis is sorted by source
x; the channel axis is sorted by absolute offset on a regular grid starting at
the minimum offset. ``trace_map[ishot, ichan]`` gives the input trace number
(row in the stored header array) or -1 for a missing trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .io import su

ERROR, WARNING, INFO = "error", "warning", "info"

TABLE_DTYPE = np.dtype([("fldr", "i4"), ("tracf", "i4"), ("cdp", "i4"),
                        ("sx", "f8"), ("gx", "f8"), ("offset", "f8"),
                        ("sdepth", "f8"), ("gdepth", "f8"),
                        ("ishot", "i4"), ("ichan", "i4")])


def build_table(hdr: np.ndarray) -> np.ndarray:
    """Physical geometry per trace from decoded SU headers (scalers applied).

    ``gdepth`` is receiver depth below the surface, taken as ``-gelev`` (the
    modelling writes gelev = -75 with scalel = -10, i.e. 7.5 m below sea level).
    ``ishot``/``ichan`` are filled later by :func:`index_cube`.
    """
    phys = su.apply_scalers(hdr)
    t = np.zeros(len(hdr), dtype=TABLE_DTYPE)
    t["fldr"] = hdr["fldr"]
    t["tracf"] = hdr["tracf"]
    t["cdp"] = hdr["cdp"]
    t["sx"] = phys["sx"]
    t["gx"] = phys["gx"]
    t["offset"] = hdr["offset"].astype(np.float64)
    t["sdepth"] = phys["sdepth"]
    t["gdepth"] = -phys["gelev"]
    t["ishot"] = -1
    t["ichan"] = -1
    return t


def _mode_step(values: np.ndarray) -> float | None:
    v = np.asarray(values, dtype=np.float64)
    v = np.abs(v[np.abs(v) > 1e-9])
    if v.size == 0:
        return None
    r = np.round(v, 6)
    u, c = np.unique(r, return_counts=True)
    return float(u[np.argmax(c)])


@dataclass
class Issue:
    severity: str
    code: str
    message: str
    count: int = 0
    examples: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"severity": self.severity, "code": self.code, "message": self.message,
                "count": int(self.count), "examples": self.examples[:10]}


@dataclass
class Geometry:
    dt: float                     # s
    ns: int
    t0: float                     # s, time of first sample
    dx: float                     # m, surface grid step
    grid_origin: float            # m, x of grid node 0
    ngrid: int                    # nodes from min to max position
    shot_x: np.ndarray            # [nshot] m, sorted
    shot_fldr: np.ndarray         # [nshot]
    offsets: np.ndarray           # [nchan] m, |offset|, regular
    cable_side: int               # -1: receivers at x < sx (gx = sx - offset); +1 ahead
    src_depth: float
    rec_depth: float

    @property
    def nshot(self) -> int:
        return len(self.shot_x)

    @property
    def nchan(self) -> int:
        return len(self.offsets)

    def grid_index(self, x) -> np.ndarray:
        return np.rint((np.asarray(x, dtype=np.float64) - self.grid_origin) / self.dx).astype(int)

    def to_dict(self) -> dict:
        return {"dt": self.dt, "ns": self.ns, "t0": self.t0, "dx": self.dx,
                "grid_origin": self.grid_origin, "ngrid": self.ngrid,
                "nshot": self.nshot, "nchan": self.nchan,
                "shot_x": self.shot_x.tolist(), "shot_fldr": self.shot_fldr.tolist(),
                "offsets": self.offsets.tolist(), "cable_side": self.cable_side,
                "src_depth": self.src_depth, "rec_depth": self.rec_depth,
                "axes": {"cube": ["shot", "channel", "time"],
                         "time": {"o": self.t0, "d": self.dt, "n": self.ns, "unit": "s"}}}

    @classmethod
    def from_dict(cls, d: dict) -> "Geometry":
        return cls(dt=d["dt"], ns=d["ns"], t0=d["t0"], dx=d["dx"],
                   grid_origin=d["grid_origin"], ngrid=d["ngrid"],
                   shot_x=np.asarray(d["shot_x"], float),
                   shot_fldr=np.asarray(d["shot_fldr"], int),
                   offsets=np.asarray(d["offsets"], float), cable_side=d["cable_side"],
                   src_depth=d["src_depth"], rec_depth=d["rec_depth"])


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def add(self, *a, **k) -> None:
        self.issues.append(Issue(*a, **k))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def ok(self) -> bool:
        return not self.errors

    def codes(self, severity: str | None = None) -> set[str]:
        return {i.code for i in self.issues if severity is None or i.severity == severity}

    def as_dict(self) -> dict:
        return {"ok": self.ok, "summary": self.summary,
                "issues": [i.as_dict() for i in self.issues]}

    def to_markdown(self, title: str = "Geometry QC") -> str:
        lines = [f"# {title}", "", f"**Status:** {'OK' if self.ok else 'FAILED'}", "",
                 "## Summary", "", "| item | value |", "|---|---|"]
        for k, v in self.summary.items():
            if isinstance(v, (list, tuple)) and len(v) > 8:
                v = f"{v[0]} … {v[-1]} ({len(v)} values)"
            lines.append(f"| {k} | {v} |")
        lines += ["", "## Issues", ""]
        if not self.issues:
            lines.append("None.")
        for i in self.issues:
            lines.append(f"- **{i.severity.upper()}** `{i.code}` ({i.count}): {i.message}")
            if i.examples:
                lines.append(f"  - examples: {i.examples[:10]}")
        return "\n".join(lines) + "\n"


def validate(hdr: np.ndarray, grid_tol: float = 1e-3,
             cdp_divisor: float | None = None,
             allow_missing: bool = True) -> tuple[Geometry | None, np.ndarray, ValidationReport]:
    """Validate a 2D regular-grid shot geometry and index it into a cube.

    Returns ``(geometry, table, report)``; ``geometry`` is None if errors make
    the cube undefined. ``table`` has ``ishot``/``ichan`` filled for every trace.
    """
    rep = ValidationReport()
    t = build_table(hdr)
    ntr = len(t)
    if ntr == 0:
        rep.add(ERROR, "empty", "no traces")
        return None, t, rep

    # -- sampling --------------------------------------------------------
    ns_u, dt_u = np.unique(hdr["ns"]), np.unique(hdr["dt"])
    if len(ns_u) != 1 or len(dt_u) != 1:
        rep.add(ERROR, "variable_sampling", f"ns values {ns_u.tolist()}, dt values {dt_u.tolist()}",
                count=max(len(ns_u), len(dt_u)))
    delrt_u = np.unique(hdr["delrt"])
    if len(delrt_u) != 1:
        rep.add(ERROR, "variable_delrt", f"delrt values {delrt_u.tolist()}", count=len(delrt_u))
    for name in ("scalco", "scalel"):
        u = np.unique(hdr[name])
        if len(u) != 1:
            rep.add(WARNING, f"variable_{name}", f"{name} varies: {u.tolist()} (applied per trace)",
                    count=len(u))

    # -- offsets vs coordinates -------------------------------------------
    dist = t["sx"] - t["gx"]
    bad = np.abs(np.abs(dist) - np.abs(t["offset"])) > 1e-3 + 1e-6 * np.abs(dist)
    if bad.any():
        idx = np.flatnonzero(bad)
        rep.add(ERROR, "offset_mismatch", "|offset| != |sx - gx|", count=bad.sum(),
                examples=[(int(i), float(t["offset"][i]), float(dist[i])) for i in idx[:10]])
    side = np.sign(dist)
    sides = np.unique(side[side != 0])
    if len(sides) > 1:
        rep.add(ERROR, "split_spread", "receivers on both sides of the source "
                "(only one-sided streamer geometry is supported)", count=len(sides))
    cable_side = -int(sides[0]) if len(sides) else -1

    # -- surface grid ------------------------------------------------------
    order = np.lexsort((t["gx"], t["sx"]))
    same_shot = np.diff(t["sx"][order]) == 0
    dgx = np.diff(t["gx"][order])[same_shot]
    dx = _mode_step(dgx)
    shot_x = np.unique(t["sx"])
    dsx = _mode_step(np.diff(shot_x))
    if dx is None:
        dx = dsx
    if dx is None:
        rep.add(ERROR, "no_grid", "cannot infer grid step (single trace per shot and single shot?)")
        return None, t, rep
    allpos = np.concatenate([t["sx"], t["gx"]])
    ref = t["gx"][0]
    origin = ref + np.round((allpos.min() - ref) / dx) * dx
    k = (allpos - origin) / dx
    off_grid = np.abs(k - np.rint(k)) > grid_tol
    if off_grid.any():
        idx = np.flatnonzero(off_grid) % ntr
        rep.add(ERROR, "off_grid", f"positions not on the {dx:g} m grid from {origin:g} m",
                count=int(off_grid.sum()),
                examples=[(int(i), float(t["sx"][i]), float(t["gx"][i])) for i in idx[:10]])
    ngrid = int(np.rint((allpos.max() - origin) / dx)) + 1

    # -- shots -------------------------------------------------------------
    if dsx is not None:
        ratio = dsx / dx
        if abs(ratio - round(ratio)) > grid_tol:
            rep.add(ERROR, "shot_step_off_grid", f"shot step {dsx:g} not a multiple of {dx:g}")
        gaps = np.diff(shot_x)
        irregular = np.abs(gaps - dsx) > grid_tol * dx
        if irregular.any():
            ii = np.flatnonzero(irregular)
            rep.add(WARNING, "irregular_shot_spacing",
                    f"shot spacing differs from {dsx:g} m (missing shots?)",
                    count=int(irregular.sum()),
                    examples=[(float(shot_x[i]), float(shot_x[i + 1])) for i in ii[:10]])
    # fldr <-> sx must be one-to-one
    pairs = np.unique(np.stack([t["fldr"].astype(np.float64), t["sx"]], axis=1), axis=0)
    if len(pairs) != len(np.unique(t["fldr"])) or len(pairs) != len(shot_x):
        rep.add(ERROR, "fldr_sx_ambiguous", "fldr and sx are not one-to-one",
                count=abs(len(pairs) - len(shot_x)))
    shot_fldr = np.array([t["fldr"][t["sx"] == x][0] for x in shot_x])

    # -- offsets / channels -------------------------------------------------
    aoff = np.abs(t["offset"])
    omin = aoff.min()
    j = (aoff - omin) / dx
    if np.any(np.abs(j - np.rint(j)) > grid_tol):
        rep.add(ERROR, "offset_off_grid", "offsets not on a regular grid", count=int(
            np.sum(np.abs(j - np.rint(j)) > grid_tol)))
    nchan = int(np.rint((aoff.max() - omin) / dx)) + 1
    offsets = omin + dx * np.arange(nchan)

    # -- indexing, duplicates, missing ---------------------------------------
    t["ishot"] = np.searchsorted(shot_x, t["sx"])
    t["ichan"] = np.rint(j).astype(np.int32)
    nshot = len(shot_x)
    flat = t["ishot"].astype(np.int64) * nchan + t["ichan"]
    u, first, counts = np.unique(flat, return_index=True, return_counts=True)
    if np.any(counts > 1):
        dup = u[counts > 1]
        rep.add(ERROR, "duplicate_trace", "more than one trace at the same (sx, gx)",
                count=int(np.sum(counts[counts > 1] - 1)),
                examples=[(float(shot_x[d // nchan]), float(offsets[d % nchan])) for d in dup[:10]])
    trace_map = -np.ones(nshot * nchan, dtype=np.int64)
    trace_map[u] = first
    trace_map = trace_map.reshape(nshot, nchan)
    missing = np.argwhere(trace_map < 0)
    if len(missing):
        rep.add(WARNING if allow_missing else ERROR, "missing_trace",
                "no trace at these (shot x, offset) positions" +
                (" — zero-filled and flagged" if allow_missing else ""),
                count=len(missing),
                examples=[(float(shot_x[a]), float(offsets[b])) for a, b in missing[:10]])
    per_shot = np.bincount(t["ishot"], minlength=nshot)

    # -- sorting -------------------------------------------------------------
    key = flat
    if np.any(np.diff(key) < 0):
        rep.add(WARNING, "unsorted", "traces not sorted by (source x, |offset|); "
                "indexing does not depend on input order", count=int(np.sum(np.diff(key) < 0)))

    # -- cdp relation ----------------------------------------------------------
    if cdp_divisor:
        cdp_exp = (t["sx"] + t["gx"]) / cdp_divisor
        bad = np.abs(t["cdp"] - cdp_exp) > 1e-6
        if bad.any():
            rep.add(WARNING, "cdp_mismatch", f"cdp != (sx + gx) / {cdp_divisor:g}",
                    count=int(bad.sum()),
                    examples=[(int(i), int(t["cdp"][i]), float(cdp_exp[i]))
                              for i in np.flatnonzero(bad)[:10]])

    # -- depths ----------------------------------------------------------------
    for name in ("sdepth", "gdepth"):
        u = np.unique(t[name])
        if len(u) != 1:
            rep.add(WARNING, f"variable_{name}", f"{name} varies: {u[:10].tolist()}", count=len(u))
    sdep, gdep = float(np.median(t["sdepth"])), float(np.median(t["gdepth"]))
    if abs(sdep - gdep) > 1e-6:
        rep.add(WARNING, "depth_mismatch",
                f"source depth {sdep} m != receiver depth {gdep} m (reciprocity assumes equal)")

    dt = float(dt_u[0]) * 1e-6
    geom = Geometry(dt=dt, ns=int(ns_u[0]), t0=float(delrt_u[0]) * 1e-3, dx=float(dx),
                    grid_origin=float(origin), ngrid=ngrid, shot_x=shot_x,
                    shot_fldr=shot_fldr, offsets=offsets, cable_side=cable_side,
                    src_depth=sdep, rec_depth=gdep)
    rep.summary = {
        "traces": ntr, "shots": nshot, "channels": nchan,
        "expected_traces": nshot * nchan, "missing_traces": int(len(missing)),
        "traces_per_shot_min_max": [int(per_shot.min()), int(per_shot.max())],
        "dt_s": dt, "ns": int(ns_u[0]), "t0_s": geom.t0,
        "grid_dx_m": dx, "grid_origin_m": float(origin), "grid_nodes": ngrid,
        "shot_step_m": dsx, "sx_range_m": [float(shot_x.min()), float(shot_x.max())],
        "gx_range_m": [float(t["gx"].min()), float(t["gx"].max())],
        "offset_range_m": [float(omin), float(aoff.max())],
        "cdp_range": [int(t["cdp"].min()), int(t["cdp"].max())],
        "fldr_range": [int(t["fldr"].min()), int(t["fldr"].max())],
        "cable_side": "receivers at x < sx" if cable_side < 0 else "receivers at x > sx",
        "src_depth_m": sdep, "rec_depth_m": gdep,
    }
    if rep.errors:
        return None, t, rep
    return geom, t, rep


def compare_geometry(t_ref: np.ndarray, t_other: np.ndarray, name: str) -> list[Issue]:
    """Datasets that will be compared trace by trace must share geometry."""
    issues = []
    if len(t_ref) != len(t_other):
        return [Issue(ERROR, f"{name}_trace_count",
                      f"{name}: {len(t_other)} traces vs {len(t_ref)} in fs")]
    for f in ("fldr", "tracf", "sx", "gx", "offset"):
        bad = t_ref[f] != t_other[f]
        if bad.any():
            issues.append(Issue(ERROR, f"{name}_{f}_differs", f"{name}: header {f} differs from fs",
                                count=int(bad.sum()), examples=np.flatnonzero(bad)[:10].tolist()))
    return issues


def cube_to_traces(cube: np.ndarray, trace_map: np.ndarray, ntr: int) -> np.ndarray:
    """Inverse of cube filling: traces ``[ntr, nt]`` in the original header order."""
    out = np.zeros((ntr, cube.shape[-1]), dtype=np.float32)
    ok = trace_map >= 0
    out[trace_map[ok]] = cube[ok]
    return out
