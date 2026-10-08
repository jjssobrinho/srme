"""Command line.

Steps:   srme <step> --config run.yaml [--variant NAME] [--set key=value ...] [--force]
Chain:   srme run --config run.yaml [--from STEP] [--to STEP] [--variant NAME]
Adapt restart:  srme adapt --config run.yaml --from-step K   (reuse adapt chain steps 0..K-1)
Other:   srme init-config | status | show-config | surange
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from . import config as cfgmod
from . import log

STEP_HELP = {
    "ingest": "SU -> cubes, geometry table and QC",
    "direct": "direct-wave removal (model / mute)",
    "nearoffset": "near-offset reconstruction (parabolic Radon)",
    "regrid": "interpolate shots and receivers to dx/2",
    "datamatrix": "reciprocity + frequency-domain data matrix",
    "operator": "surface-multiple operator A (wavelet calibration, anti-alias)",
    "predict": "multiple prediction (one-pass or iterative SRME)",
    "adapt": "adaptive subtraction: a chain of adaptive steps (L2, wavelet, curvelet)",
    "qc": "metrics and figures comparing adapt variants",
}


def step_module(step: str):
    return importlib.import_module(f".stages.{step}", __package__)


def chain(cfg: cfgmod.Config) -> list[str]:
    """Steps of the configured flow, in order (regrid only if the data matrix uses it)."""
    steps = ["ingest", "direct", "nearoffset"]
    if cfg.datamatrix.input.split("@")[0] == "regrid":
        steps.append("regrid")
    return steps + ["datamatrix", "operator", "predict", "adapt", "qc"]


def with_variant(cfg: cfgmod.Config, variant: str, steps: list[str]) -> cfgmod.Config:
    """Rewire inputs that point at steps of this chain to their ``@variant`` outputs, so a
    whole chain can run as a variant next to the base run."""
    raw = cfg.to_dict()
    refs = {"direct": ["input"], "nearoffset": ["input"], "regrid": ["input"],
            "datamatrix": ["input"], "operator": ["input", "direct"],
            "predict": ["input", "operator"], "adapt": ["input", "target"]}
    for st, keys in refs.items():
        for k in keys:
            if raw[st][k] in steps:
                raw[st][k] = f"{raw[st][k]}@{variant}"
    raw["qc"]["compare"] = [f"{c}@{variant}" if c in steps else c for c in raw["qc"]["compare"]]
    return cfgmod.from_dict(raw)


def _load(args) -> cfgmod.Config:
    return cfgmod.load(args.config, args.set)


def _step_kwargs(step: str, args) -> dict:
    k = getattr(args, "from_step_index", None)
    return {"from_step": k} if step == "adapt" and k is not None else {}


def _cmd_step(args) -> int:
    cfg = _load(args)
    step_module(args.command).run(cfg, force=args.force, allow_stale=args.allow_stale,
                                  variant=args.variant, **_step_kwargs(args.command, args))
    return 0


def _cmd_run(args) -> int:
    cfg = _load(args)
    steps = chain(cfg)
    for s in (args.from_step, args.to_step):
        if s and s not in steps:
            raise cfgmod.ConfigError(f"'{s}' is not in this chain: {steps}")
    a = steps.index(args.from_step) if args.from_step else 0
    b = steps.index(args.to_step) + 1 if args.to_step else len(steps)
    todo = steps[a:b]
    if args.from_step_index is not None and "adapt" not in todo:
        raise cfgmod.ConfigError("--from-step applies to adapt, which is not in the selected range")
    if args.variant:
        cfg = with_variant(cfg, args.variant, todo)
    for st in todo:
        log.get().info(f"=== {st}{'@' + args.variant if args.variant else ''}")
        step_module(st).run(cfg, force=args.force, allow_stale=args.allow_stale,
                            variant=args.variant, **_step_kwargs(st, args))
    return 0


def _cmd_init(args) -> int:
    from pathlib import Path

    from . import template
    datasets = {"fs": Path(args.fs).name}
    for k in ("gh", "mult"):
        p = getattr(args, k)
        if p:
            datasets[k] = str(Path(p).resolve())
    info = template.probe(args.fs)
    text = template.render(args.name, str(Path(args.fs).resolve().parent), datasets, info,
                           direct_model=str(Path(args.direct_model).resolve())
                           if args.direct_model else None,
                           include=args.include)
    if args.out:
        out = Path(args.out)
        if out.exists() and not args.force:
            raise RuntimeError(f"{out} exists (use --force)")
        out.write_text(text)
        cfgmod.load(out)                       # must parse and validate
        print(f"wrote {out}")
    else:
        print(text)
    return 0


def _cmd_status(args) -> int:
    from . import store
    cfg = _load(args)
    rows = store.status(cfg, verify=args.verify)
    print(f"run '{cfg.run.name}' in {store.stage_dir(cfg, 'x').parent}")
    for r in rows:
        print(f"  {r['stage']:22s} {r['state']:9s} {r.get('finished') or ''}")
        for why in r.get("reasons", []):
            print(f"      - {why}")
        for name in r.get("modified_outputs", []):
            print(f"      - output modified after the stage finished: {name}")
    bad = [r["stage"] for r in rows if r["state"] in ("stale", "modified")]
    if bad:
        todo = sorted({s for b in bad for s in (store.rerun_from(cfg, b) or [b])},
                      key=store._order)
        print(f"  rerun with --force, in order: {', '.join(todo)}")
    return 1 if bad else 0


def _cmd_surange(args) -> int:
    from .io import su
    hdr, f = su.read_headers(args.file, args.ntr)
    print(f"{args.file}: {f.ntr} traces in file, ns={f.ns}, byteorder={f.byteorder!r}; "
          f"ranges over first {len(hdr)} traces")
    for k, (lo, hi) in su.surange(hdr).items():
        print(f"  {k:9s} {lo} {hi}")
    return 0


def _cmd_show_config(args) -> int:
    cfg = _load(args) if args.config else cfgmod.Config()
    print(json.dumps(cfg.to_dict(), indent=2))
    return 0


def _common(sp, config_required=True):
    sp.add_argument("--config", required=config_required)
    sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. adapt.chain.0.params.win_x=64")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="srme", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_ in STEP_HELP.items():
        sp = sub.add_parser(name, help=help_)
        _common(sp)
        sp.add_argument("--variant", help="write to <step>@<variant>")
        sp.add_argument("--force", action="store_true", help="replace existing output")
        sp.add_argument("--allow-stale", action="store_true",
                        help="read stale upstream stages (recorded in provenance)")
        if name == "adapt":
            sp.add_argument("--from-step", dest="from_step_index", type=int, metavar="K",
                            help="reuse chain steps 0..K-1 of the existing output and "
                                 "recompute from step K (implies --force)")
        sp.set_defaults(func=_cmd_step)
    sp = sub.add_parser("run", help="run the configured chain of steps")
    _common(sp)
    sp.add_argument("--from", dest="from_step", choices=list(STEP_HELP))
    sp.add_argument("--to", dest="to_step", choices=list(STEP_HELP))
    sp.add_argument("--variant", help="run every step as <step>@<variant>, wired together")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--allow-stale", action="store_true")
    sp.add_argument("--from-step", dest="from_step_index", type=int, metavar="K",
                    help="adapt: reuse chain steps 0..K-1 and recompute from step K")
    sp.set_defaults(func=_cmd_run)
    sp = sub.add_parser("init-config", help="write a commented run YAML from an SU file")
    sp.add_argument("--fs", required=True, help="input SU with free-surface multiples")
    sp.add_argument("--gh", help="optional multiple-free reference SU")
    sp.add_argument("--mult", help="optional multiples reference SU")
    sp.add_argument("--direct-model", help="optional direct-wave model (RSF/SU/NPY)")
    sp.add_argument("--include", help="dataset profile YAML to include")
    sp.add_argument("--name", required=True)
    sp.add_argument("--out", help="output YAML (stdout if omitted)")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_cmd_init)
    sp = sub.add_parser("status", help="which stages are current, stale or missing")
    _common(sp)
    sp.add_argument("--verify", action="store_true", help="re-hash every output file")
    sp.set_defaults(func=_cmd_status)
    sp = sub.add_parser("surange", help="header ranges of the first N traces")
    sp.add_argument("file")
    sp.add_argument("--ntr", type=int, default=300)
    sp.set_defaults(func=_cmd_surange)
    sp = sub.add_parser("show-config", help="print the resolved config")
    _common(sp, config_required=False)
    sp.set_defaults(func=_cmd_show_config)
    args = p.parse_args(argv)
    log.setup_console(10 if args.verbose else 20)
    try:
        return args.func(args)
    except (cfgmod.ConfigError, RuntimeError, ValueError) as e:
        log.get().error(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
