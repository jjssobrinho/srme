"""Command-line entry point: ``srme <stage> --config run.yaml [--force]``."""

from __future__ import annotations

import argparse
import json
import sys

from . import config as cfgmod
from . import log


def _cmd_stage(args) -> int:
    from .stages import adapt, ingest, precondition, predict, qc
    stages = {"ingest": ingest.run, "precondition": precondition.run, "predict": predict.run,
              "adapt": adapt.run, "qc": qc.run}
    cfg = cfgmod.load(args.config)
    stages[args.command](cfg, force=args.force, allow_stale=args.allow_stale)
    return 0


def _cmd_status(args) -> int:
    """State of each stage of a run: ok / stale (and why) / missing / modified."""
    from . import store
    cfg = cfgmod.load(args.config)
    rows = store.status(cfg, verify=args.verify)
    print(f"run '{cfg.run.name}' in {store.stage_dir(cfg, 'x').parent}")
    for r in rows:
        print(f"  {r['stage']:13s} {r['state']:9s} {r.get('finished') or ''}")
        for why in r.get("reasons", []):
            print(f"      - {why}")
        for name in r.get("modified_outputs", []):
            print(f"      - output modified after the stage finished: {name}")
    stale = [r["stage"] for r in rows if r["state"] in ("stale", "modified")]
    if stale:
        todo = store.rerun_from(cfg, stale[0]) or stale
        print(f"  rerun with --force, in order: {', '.join(todo)}")
    return 1 if stale else 0


def _cmd_surange(args) -> int:
    """Header ranges of the first N traces only (cheap; never loads trace data)."""
    from .io import su
    hdr, f = su.read_headers(args.file, args.ntr)
    print(f"{args.file}: {f.ntr} traces in file, ns={f.ns}, byteorder={f.byteorder!r}; "
          f"ranges over first {len(hdr)} traces")
    for k, (lo, hi) in su.surange(hdr).items():
        print(f"  {k:9s} {lo} {hi}")
    return 0


def _cmd_show_config(args) -> int:
    cfg = cfgmod.load(args.config) if args.config else cfgmod.Config()
    print(json.dumps(cfg.to_dict(), indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="srme", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_ in [("ingest", "SU -> cubes, geometry table and QC"),
                        ("precondition", "direct wave, near offsets, reciprocity, data matrix"),
                        ("predict", "surface-multiple prediction (one-pass or iterative SRME)"),
                        ("adapt", "adaptive matching (L2 or L1) and subtraction"),
                        ("qc", "metrics and figures on available stage outputs")]:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", required=True)
        sp.add_argument("--force", action="store_true",
                        help="replace this stage's existing output directory")
        sp.add_argument("--allow-stale", action="store_true",
                        help="read upstream stages even if they are stale (recorded in provenance)")
        sp.set_defaults(func=_cmd_stage)
    sp = sub.add_parser("status", help="show which stages are current, stale or missing")
    sp.add_argument("--config", required=True)
    sp.add_argument("--verify", action="store_true",
                    help="also re-hash every output file against its provenance")
    sp.set_defaults(func=_cmd_status)
    sp = sub.add_parser("surange", help="header ranges of the first N traces")
    sp.add_argument("file")
    sp.add_argument("--ntr", type=int, default=300)
    sp.set_defaults(func=_cmd_surange)
    sp = sub.add_parser("show-config", help="print the resolved config (defaults if none)")
    sp.add_argument("--config")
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
