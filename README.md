# srme — 2D SRME flow (ingest → precondition → predict → adapt → qc)

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/pytest                      # single-threaded, synthetic fixtures only (~1-2 min; budget 7 min)
.venv/bin/srme ingest --config configs/smoke40.yaml
.venv/bin/srme precondition --config configs/smoke40.yaml
.venv/bin/srme predict --config configs/smoke40.yaml
.venv/bin/srme adapt --config configs/smoke40.yaml
.venv/bin/srme qc --config configs/smoke40.yaml
.venv/bin/srme status --config configs/smoke40.yaml   # ok / stale / missing per stage
.venv/bin/srme surange FILE.su --ntr 300   # header ranges of first N traces only
```

Each stage writes `srme_runs/<run>/<stage>/` atomically (temp dir + rename),
refuses to overwrite an existing stage without `--force`, refuses to read a
stale upstream (one rerun with different outputs since it was consumed) unless
`--allow-stale` is given, and records
`provenance.json` (input sha256, upstream stages, full config, code version,
environment, output sha256), `config.resolved.yaml` and a JSON-lines `stage.log`.

See `docs/RUNBOOK.md` for the production run plan, `docs/THEORY.md` for the
equations and conventions, and `docs/DESIGN.md` for methods, limits and
measured accuracy.

## Stage 1 — ingest (implemented)

Outputs: `fs.npy`, `gh.npy`, `mult.npy` float32 [shot, channel, time];
`headers_<ds>.npy` (raw 240-byte headers, bit-exact); `trace_map.npy`
[shot, channel] → header row (-1 = missing); `geometry_table.npy`;
`geometry.json`; `geometry_qc.{json,md}`; `shotwat.npy` [channel, time] (unscaled).

The geometry is derived from the headers: grid step from the receiver spacing,
origin from the minimum position, shot and offset axes from the data. The
validator rejects off-grid positions, |offset| ≠ |sx − gx|, duplicates, split
spreads, variable sampling and fs/gh/mult header disagreement. It warns on
missing traces (zero-filled and flagged), missing shots, unsorted input,
cdp ≠ (sx + gx)/25 and source/receiver depth mismatch.
The SU header map is documented in `srme/io/su.py`.

## Stage 2 — precondition (implemented)

Outputs: `pre.npy` [shot, offset 0..max, time] (direct wave removed, near
offsets reconstructed), `trace_flags.npy`, `P_f.npy` complex64 [freq, grid node,
shot], `dm_source.npy`, `dm_flags.npy`, `datamatrix.json`,
`precondition_qc.json`. Methods and limits are in `docs/DESIGN.md`.

## Stage 3 — predict (implemented)

Outputs: `pred.npy` [shot, channel, time] (recorded geometry, input to adapt),
`pred_full.npy` (offsets 0..max), `prediction.su` (original fs headers), `A.npy`,
`operator.json` (source calibration from shotwat), `p0.npy` (iterative only),
`prediction_qc.json` (diagnostic fit to the reference `mult`). The operator
derivation and its verification are in `docs/DESIGN.md`.

## Stage 4 — adapt (implemented)

Outputs: `matched.npy`, `demult.npy` (= fs − matched) [shot, channel, time],
`filters.npy`, `windows.json`, `demult.su`, `matched.su`, `adapt_qc.json`.
L2 filters shared per time-offset window, blended with an exact partition of
unity. The leakage behaviour is described in `docs/DESIGN.md`.

## Stage 5 — qc (implemented)

Outputs: `metrics.json` (region × time window × offset band, focus cases,
per-shot curves), `qc_summary.md`, `figures/` (common-clip panels, spectra,
residual vs shot). It runs on whatever stage outputs exist. The same mute is
applied to every dataset.
