"""Step ``datamatrix`` — reciprocity and frequency-domain data matrix.

Input: a gather set (``nearoffset`` or ``regrid``, any variant).
Outputs: ``P_f.npy`` complex64 [freq, grid node, shot], ``dm_source.npy``,
``dm_flags.npy``, ``datamatrix.json`` (frequency axis + the gather set's grid, incl.
the mapping back to the acquisition traces), ``datamatrix_qc.json`` (coverage).
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import log, spectral
from ..precond import datamatrix as dm
from ..store import StageReader, StageWriter
from .common import load_gather_set, out_name

STEP = "datamatrix"


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.datamatrix
    up = StageReader(cfg, c.input, allow_stale=allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        w.add_upstream(up)
        gathers, flags, grid = load_gather_set(up)
        shot_grid = np.asarray(grid["shot_grid"])
        nshot, nfull, ns = gathers.shape
        src, dflags = dm.build_index(shot_grid, grid["ngrid"], flags, grid["cable_side"],
                                     reciprocity=c.reciprocity)
        cov = dm.coverage(dflags, shot_grid)
        log.kv(logger, "coverage (shot nodes)", **cov["shot_nodes"])
        w.save_array("dm_source", src, {"axes": ["grid_node", "shot"],
                                        "index": "shot * nfull + offset_index", "nfull": nfull})
        w.save_array("dm_flags", dflags, {"axes": ["grid_node", "shot"],
                                          "legend": {str(k): v for k, v in dm.FLAG_NAMES.items()}})
        nfft = spectral.nfft_for(ns, c.pad_factor)
        bins, freqs = spectral.freq_bins(nfft, grid["dt"], c.fmin, c.fmax)
        spectra = np.empty((nshot, nfull, len(bins)), dtype=np.complex64)
        for s0 in range(0, nshot, 50):
            spectra[s0:s0 + 50] = spectral.to_freq(np.asarray(gathers[s0:s0 + 50]), nfft, bins,
                                                   grid["t0"], grid["dt"])
        P = w.create_array("P_f", (len(bins), grid["ngrid"], nshot), np.complex64,
                           {"axes": ["freq", "grid_node", "shot"]})
        dm.assemble(P, spectra, src, c.freq_block)
        if c.offset_taper > 0:
            hmax = grid["dx"] * (nfull - 1)
            wt = dm.offset_taper_weights(grid["ngrid"], shot_grid, grid["dx"], hmax, c.offset_taper)
            for f0 in range(0, P.shape[0], c.freq_block):
                P[f0:f0 + c.freq_block] *= wt[None]
            log.kv(logger, "offset taper applied", taper_m=c.offset_taper, hmax_m=hmax)
        P.flush()
        del P, spectra
        w.save_json("datamatrix.json", {
            **grid, "nfft": nfft, "ns": ns, "pad_factor": c.pad_factor,
            "freq_bins": bins.tolist(), "freqs": freqs.tolist(),
            "df": 1.0 / (nfft * grid["dt"]), "nfull": nfull, "reciprocity": c.reciprocity,
            "offset_taper": c.offset_taper,
            "convention": "P(f) = sum_t p(t) exp(-i 2 pi f t), rows receivers, columns shots"})
        w.save_json("datamatrix_qc.json", {"coverage": cov})
        log.kv(logger, "data matrix", nfreq=len(bins), ngrid=grid["ngrid"], nshot=nshot,
               dx=grid["dx"], nfft=nfft)
