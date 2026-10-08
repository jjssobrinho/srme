# srme — 2D SRME flow, step by step and dataset-independent

Steps: `ingest → direct → nearoffset → [regrid] → datamatrix → operator → predict →
adapt → qc`. Each step is its own command with its own YAML section, reads only its
named inputs, writes `srme_runs/<run>/<step>[@variant]/` with provenance, and can be
rerun alone or as a variant. Adaptive subtraction is a chain of interchangeable
steps (global/local L2 or L1, wavelet-domain unary Wiener, curvelet separation; shot,
common-offset or common-receiver gathers), with QC after every step.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test]'
OMP_NUM_THREADS=1 .venv/bin/pytest                        # synthetic fixtures only, ~2.5 min

# new dataset: commented YAML with every parameter and suggested defaults
.venv/bin/srme init-config --fs data/fs.su --gh data/gh.su --mult data/mult.su \
    --direct-model data/direct.rsf --name myrun --out configs/myrun.yaml

.venv/bin/srme run    --config configs/myrun.yaml         # whole chain
.venv/bin/srme adapt  --config configs/myrun.yaml --variant w64 --set adapt.chain.0.params.win_x=64
.venv/bin/srme qc     --config configs/myrun.yaml --variant cmp --set "qc.compare=[adapt, adapt@w64]"
.venv/bin/srme status --config configs/myrun.yaml --verify
```

Documentation:

| file | contents |
|---|---|
| `docs/WORKFLOW.md` | every step: inputs, outputs, main parameters and defaults; the adapt chain; CLI |
| `docs/THEORY.md` | equations and conventions (Fourier sign, data matrix, operator A, 2D vs 3D) |
| `docs/DESIGN.md` | methods, limits and measured accuracy (near offsets, operator, aliasing, regrid, adapt, QC) |
| `docs/RUNBOOK.md` | the Marmousi-II production plan: commands, cost per step, what to check |

Dataset specifics live in profiles (`profiles/marmousi_ii.yaml`); run configs
(`configs/*.yaml`) `include:` a profile and set only what differs.
