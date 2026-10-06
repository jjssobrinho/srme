"""Step ``nearoffset`` — reconstruction of the missing near offsets (0 .. min offset).

Input: ``direct`` (data with the direct wave removed); geometry from its ingest.
Output: a gather set (see stages.common): gathers on the full offset axis
0 .. max offset at the acquisition grid step, flags (1 measured, 2 reconstructed in
CMP domain, 3 reconstructed in shot domain, 0 missing), grid.json; nearoffset_qc.json.
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import log
from ..precond import nearoffset as nomod
from ..store import StageReader, StageWriter
from .common import find_upstream, geometry, out_name, save_gather_set

STEP = "nearoffset"
LEGEND = {"0": "missing", "1": "measured", "2": "reconstructed_cmp", "3": "reconstructed_shot"}


def params(cfg: cfgmod.Config) -> nomod.Params:
    c = cfg.nearoffset
    return nomod.Params(velocity=cfg.nmo_velocity(), fit_offset_max=c.fit_offset_max,
                        min_fold=c.min_fold, q_min=c.q_min, q_max=c.q_max, nq=c.nq,
                        fmax=c.fmax, damping=c.damping, sparse_iters=c.sparse_iters,
                        max_stretch=c.max_stretch, upsample=c.upsample, domain=c.domain)


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.nearoffset
    up = StageReader(cfg, c.input, allow_stale=allow_stale)
    ing = find_upstream(cfg, up, "ingest", allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        w.add_upstream(up)
        w.add_upstream(ing)
        g = geometry(ing)
        data = np.asarray(up.array("data"))
        present = np.asarray(ing.array("trace_map")) >= 0
        shot_grid = g.grid_index(g.shot_x)
        if c.method == "parabolic_radon":
            res = nomod.reconstruct(data, present, shot_grid, g.offsets, g.dx, g.dt, params(cfg),
                                    cable_side=g.cable_side,
                                    holdout_every=c.holdout_every if c.holdout_qc else 0,
                                    log=lambda m: logger.info(m))
            full, flags, stats = res.full, res.flags, res.stats
        else:
            j0 = int(round(g.offsets[0] / g.dx))
            full = np.zeros((g.nshot, j0 + g.nchan, g.ns), np.float32)
            full[:, j0:] = data
            flags = np.zeros(full.shape[:2], np.int8)
            flags[:, j0:] = np.where(present, nomod.MEASURED, nomod.MISSING)
            stats = {"targets": int(g.nshot * j0), "method": "none"}
        log.kv(logger, "near offsets", **{k: v for k, v in stats.items()
                                          if not isinstance(v, (list, dict))})
        nfull = full.shape[1]
        save_gather_set(w, full, flags, {
            "dx": g.dx, "grid_origin": g.grid_origin, "ngrid": g.ngrid,
            "shot_grid": shot_grid.tolist(), "orig_shot_index": list(range(g.nshot)),
            "offset_step": 1, "nfull_orig": nfull, "cable_side": g.cable_side,
            "t0": g.t0, "dt": g.dt, "offsets": (g.dx * np.arange(nfull)).tolist()}, LEGEND)
        w.save_json("nearoffset_qc.json", {"method": c.method, **stats})
