"""Stage 1 — ingest: SU files -> gather cubes + geometry table + geometry QC.

Outputs (``<run>/ingest/``):

* ``<ds>.npy``            float32 [shot, channel, time] for each dataset (fs, gh, mult…);
                          missing traces are zero and flagged in ``trace_map``.
* ``headers_<ds>.npy``    uint8 [ntr, 240] raw SU headers of the selected traces in
                          input order and byte order (``headers_<ds>.json`` says which).
* ``trace_map.npy``       int64 [shot, channel] -> row in ``headers_*`` (-1 = missing).
* ``geometry_table.npy``  structured per-trace table (fldr, tracf, cdp, sx, gx, offset,
                          depths, ishot, ichan), same row order as the headers.
* ``geometry.json``       axes and sampling (see :class:`srme.geometry.Geometry`).
* ``geometry_qc.json/.md`` validation report.
* ``shotwat.npy``         float32 [channel, time], raw (unscaled) direct-wave model,
                          if configured. Scaling to SU amplitude happens in precondition.
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log
from ..io import rsf, su
from ..store import StageWriter

STAGE = "ingest"
SHOT_BLOCK = 50          # shots per read block (bounded memory)


class GeometryError(RuntimeError):
    pass


def _select(hdr: np.ndarray, cfg: cfgmod.Config) -> np.ndarray:
    keep = np.ones(len(hdr), dtype=bool)
    if cfg.data.fldr_min is not None:
        keep &= hdr["fldr"] >= cfg.data.fldr_min
    if cfg.data.fldr_max is not None:
        keep &= hdr["fldr"] <= cfg.data.fldr_max
    return np.flatnonzero(keep)


def _fill_cube(out: np.ndarray, f: su.SUFile, rows: np.ndarray, trace_map: np.ndarray) -> None:
    """Copy traces into ``out[shot, chan, :]`` block by block."""
    mm = f.memmap()
    for s0 in range(0, trace_map.shape[0], SHOT_BLOCK):
        tm = trace_map[s0:s0 + SHOT_BLOCK]
        ok = tm >= 0
        block = np.zeros(tm.shape + (f.ns,), dtype=np.float32)
        block[ok] = mm["data"][rows[tm[ok]]]
        out[s0:s0 + SHOT_BLOCK] = block


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False) -> None:
    logger = log.get(STAGE)
    with StageWriter(cfg, STAGE, force=force) as w:
        # ---- reference dataset (fs) defines the geometry ------------------
        names = list(cfg.data.datasets)
        names.remove("fs")
        names.insert(0, "fs")
        files, tables, rows = {}, {}, None
        geom = trace_map = None
        report = None
        for name in names:
            path = cfgmod.resolve_data_path(cfg, cfg.data.datasets[name])
            w.add_input(path, cfg.ingest.hash_mode)
            f = su.detect(path)
            files[name] = f
            log.kv(logger, "opened SU", dataset=name, path=str(path), ntr=f.ntr, ns=f.ns,
                   byteorder=f.byteorder)
            hdr_all = f.headers()
            if name == "fs":
                rows = _select(hdr_all, cfg)
                if rows.size == 0:
                    raise GeometryError("shot selection is empty")
                hdr = hdr_all[rows]
                geom, table, report = geo.validate(
                    hdr, grid_tol=cfg.ingest.grid_tol, cdp_divisor=cfg.ingest.cdp_divisor,
                    allow_missing=cfg.ingest.allow_missing)
                report.summary["selected_traces"] = int(rows.size)
                report.summary["input_traces"] = int(f.ntr)
                tables[name] = table
            else:
                if f.ns != files["fs"].ns or f.ntr != files["fs"].ntr:
                    report.add(geo.ERROR, f"{name}_shape",
                               f"{name}: ntr={f.ntr}, ns={f.ns} vs fs ntr={files['fs'].ntr}, "
                               f"ns={files['fs'].ns}")
                    continue
                t_other = geo.build_table(hdr_all[rows])
                report.issues.extend(geo.compare_geometry(tables["fs"], t_other, name))

        w.save_json("geometry_qc.json", report.as_dict())
        w.path("geometry_qc.md").write_text(report.to_markdown())
        for i in report.issues:
            log.kv(logger, i.message, level=40 if i.severity == geo.ERROR else 30,
                   code=i.code, count=i.count)
        if not report.ok or geom is None:
            raise GeometryError(
                f"geometry validation failed: {sorted(report.codes(geo.ERROR))}; "
                f"see {w.path('geometry_qc.md')}")
        trace_map = np.full((geom.nshot, geom.nchan), -1, dtype=np.int64)
        table = tables["fs"]
        trace_map[table["ishot"], table["ichan"]] = np.arange(len(table))
        log.kv(logger, "geometry ok", **{k: report.summary[k] for k in
               ("shots", "channels", "missing_traces", "grid_dx_m", "grid_nodes")})

        # ---- outputs --------------------------------------------------------
        w.save_json("geometry.json", geom.to_dict())
        w.save_array("geometry_table", table, {"rows": "selected input traces, input order"})
        w.save_array("trace_map", trace_map,
                     {"axes": ["shot", "channel"], "missing": -1,
                      "meaning": "row index into headers_<ds> / geometry_table"})
        cube_meta = {"axes": ["shot", "channel", "time"], "geometry": "geometry.json",
                     "units": "as in SU file"}
        for name in names:
            f = files[name]
            w.save_array(f"headers_{name}", f.raw_headers(rows),
                         {"byteorder": f.byteorder, "source": str(f.path),
                          "rows": "selected input traces, input order"})
            cube = w.create_array(name, (geom.nshot, geom.nchan, geom.ns), np.float32,
                                  {**cube_meta, "dataset": name, "source": str(f.path)})
            _fill_cube(cube, f, rows, trace_map)
            cube.flush()
            log.kv(logger, "cube written", dataset=name, shape=list(cube.shape),
                   rms=float(np.sqrt(np.mean(np.square(cube, dtype=np.float64)))))
            del cube

        # ---- direct-wave model ------------------------------------------------
        if cfg.data.shotwat:
            p = cfgmod.resolve_data_path(cfg, cfg.data.shotwat)
            w.add_input(p, "full")
            arr, info = rsf.read_rsf(p)
            if info["binary"] != "stdin":
                w.add_input(info["binary"] if info["binary"].startswith("/")
                            else p.parent / info["binary"], "full")
            ax = info["axes"]
            if arr.ndim != 2 or ax[1]["n"] != geom.ns or ax[2]["n"] != geom.nchan:
                raise GeometryError(f"shotwat shape {arr.shape} does not match "
                                    f"[nchan={geom.nchan}, ns={geom.ns}]")
            if abs(ax[1]["d"] - geom.dt) > 1e-9:
                raise GeometryError(f"shotwat d1={ax[1]['d']} != dt={geom.dt}")
            w.save_array("shotwat", arr, {"axes": ["channel", "time"], "scaled": False,
                                          "note": "fs direct wave = 0.5 * 1e6 * shotwat",
                                          "rsf_axes": ax})
