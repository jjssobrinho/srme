"""Stage output directories: ``<run.root>/<run.name>/<stage>/``.

Contract
--------
* A stage writes into a private temporary directory and renames it into place
  only after success, so a stage directory is either complete or absent.
* An existing stage directory is never overwritten unless ``force=True``; then
  the replacement is logged and recorded in the new provenance.
* Arrays are ``<name>.npy`` (memory-mappable) with a ``<name>.json`` sidecar
  (shape, dtype, axes and any stage-specific metadata).
* ``provenance.json`` records inputs (file hashes), upstream stages, the full
  config, code version, environment, timestamps and sha256 of every output.
* Staleness: a stage is stale when an upstream stage's current output hashes
  differ from those it consumed (recorded in its provenance), or when an
  upstream is itself stale. Reading a stale stage raises StaleUpstreamError
  unless explicitly allowed; the allowance is recorded in the consumer's
  provenance. Hashes, not timestamps, are compared, so a rerun that reproduces
  identical outputs does not invalidate downstream stages.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import config as cfgmod
from . import log, provenance

PROVENANCE = "provenance.json"
STAGES = cfgmod.STEPS
# Not compared for staleness: the resolved config also holds later stages'
# sections, which do not change this stage's data.
_NOT_DATA = {"config.resolved.yaml"}


class StageExistsError(RuntimeError):
    pass


class StageMissingError(RuntimeError):
    pass


class StaleUpstreamError(RuntimeError):
    pass


def _data_hashes(outputs: dict) -> dict:
    return {k: v for k, v in (outputs or {}).items() if k not in _NOT_DATA}


def stale_reasons(cfg: cfgmod.Config, stage: str, _memo: dict | None = None) -> list[str]:
    """Why ``stage`` (completed) is stale; empty list if it is current."""
    memo = {} if _memo is None else _memo
    if stage in memo:
        return memo[stage]
    prov = read_json(stage_dir(cfg, stage) / PROVENANCE)
    reasons: list[str] = []
    for up, rec in (prov.get("upstream") or {}).items():
        p = stage_dir(cfg, up) / PROVENANCE
        if not p.exists():
            reasons.append(f"'{up}' no longer exists")
            continue
        cur = read_json(p)
        if _data_hashes(cur.get("outputs_sha256")) != _data_hashes(rec.get("outputs_sha256")):
            reasons.append(f"'{up}' changed: '{stage}' used the version finished "
                           f"{rec.get('finished')}, current one finished {cur.get('finished')}")
        reasons += [f"'{up}' is stale ({r})" for r in stale_reasons(cfg, up, memo)]
    memo[stage] = reasons
    return reasons


def rerun_from(cfg: cfgmod.Config, stage: str) -> list[str]:
    """Stages to rerun (in order) to make ``stage`` current: every stale stage in
    its upstream chain, plus ``stage`` itself if stale."""
    memo: dict = {}
    chain: set[str] = set()

    def walk(name):
        if name in chain or not (stage_dir(cfg, name) / PROVENANCE).exists():
            return
        chain.add(name)
        for up in (read_json(stage_dir(cfg, name) / PROVENANCE).get("upstream") or {}):
            walk(up)

    walk(stage)
    return sorted((s for s in chain if stale_reasons(cfg, s, memo)), key=_order)


def status(cfg: cfgmod.Config, verify: bool = False) -> list[dict]:
    """State of every known stage of the run (for ``srme status``)."""
    out = []
    memo: dict = {}
    names = existing_stages(cfg)
    base = [s for s in STAGES if s not in names]
    for s in sorted(names + base, key=_order):
        d = stage_dir(cfg, s)
        row = {"stage": s, "path": str(d)}
        if not (d / PROVENANCE).exists():
            row["state"] = "missing"
            out.append(row)
            continue
        prov = read_json(d / PROVENANCE)
        reasons = stale_reasons(cfg, s, memo)
        row.update({"state": "stale" if reasons else "ok", "finished": prov.get("finished"),
                    "reasons": reasons})
        if verify:
            bad = [n for n, h in prov.get("outputs_sha256", {}).items()
                   if not (d / n).exists() or provenance.file_hash(d / n)["sha256"] != h]
            row["modified_outputs"] = bad
            if bad:
                row["state"] = "modified"
        out.append(row)
    return out


def stage_dir(cfg: cfgmod.Config, stage: str) -> Path:
    """``stage`` is a step name, optionally with a variant: ``predict@fine``."""
    return Path(cfg.run.root) / cfg.run.name / stage


def step_of(stage: str) -> str:
    return stage.split("@", 1)[0]


def _order(stage: str):
    st = step_of(stage)
    return (STAGES.index(st) if st in STAGES else len(STAGES), stage)


def existing_stages(cfg: cfgmod.Config) -> list[str]:
    root = Path(cfg.run.root) / cfg.run.name
    if not root.is_dir():
        return []
    names = [p.name for p in root.iterdir() if (p / PROVENANCE).exists()]
    return sorted(names, key=_order)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


class StageWriter:
    """Context manager owning one stage's output directory."""

    def __init__(self, cfg: cfgmod.Config, stage: str, force: bool = False):
        self.cfg = cfg
        self.stage = stage
        self.force = force
        self.final = stage_dir(cfg, stage)
        self.tmp = self.final.parent / f".{stage}.tmp-{time.strftime('%Y%m%dT%H%M%S')}"
        self.inputs: list[dict] = []
        self.upstream: dict[str, dict] = {}
        self.extra: dict = {}
        self.logger = log.get(stage)
        self._handler = None

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "StageWriter":
        if self.final.exists() and not self.force:
            raise StageExistsError(
                f"{self.final} exists; rerun with --force to replace it")
        self.tmp.mkdir(parents=True, exist_ok=False)
        self._handler = log.add_file(self.tmp / "stage.log")
        self.started = provenance.now()
        self._t0 = time.perf_counter()
        log.kv(self.logger, "stage start", stage=self.stage, out=str(self.final))
        cfgmod.dump(self.cfg, self.tmp / "config.resolved.yaml")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                log.kv(self.logger, "stage failed; partial output kept",
                       level=40, partial=str(self.tmp), error=repr(exc))
                return False
            self._finish()
            return False
        finally:
            if self._handler is not None:
                self._handler.close()
                log.get().removeHandler(self._handler)

    def _finish(self) -> None:
        outputs = {}
        for p in sorted(self.tmp.rglob("*")):
            name = p.relative_to(self.tmp).as_posix()
            if p.is_file() and name not in (PROVENANCE, "stage.log"):
                outputs[name] = provenance.file_hash(p)["sha256"]
        replaced = None
        if self.final.exists():
            old = read_json(self.final / PROVENANCE) if (self.final / PROVENANCE).exists() else {}
            replaced = {"finished": old.get("finished"), "path": str(self.final),
                        "outputs_changed": _data_hashes(old.get("outputs_sha256"))
                        != _data_hashes(outputs)}
            log.kv(self.logger, "replacing existing stage output (--force)",
                   level=30, path=str(self.final), outputs_changed=replaced["outputs_changed"])
        elapsed = time.perf_counter() - self._t0
        log.kv(self.logger, "stage done", stage=self.stage, seconds=round(elapsed, 2))
        write_json(self.tmp / PROVENANCE, {
            "stage": self.stage,
            "started": self.started,
            "finished": provenance.now(),
            "elapsed_s": elapsed,
            "inputs": self.inputs,
            "upstream": self.upstream,
            "outputs_sha256": outputs,
            "config": self.cfg.to_dict(),
            "code": provenance.code_version(),
            "environment": provenance.environment(),
            "replaced": replaced,
            **self.extra,
        })
        if self.final.exists():
            shutil.rmtree(self.final)
        self.tmp.rename(self.final)
        if replaced and replaced["outputs_changed"]:
            after = [s for s in existing_stages(self.cfg)
                     if self.stage in (read_json(stage_dir(self.cfg, s) / PROVENANCE)
                                       .get("upstream") or {})]
            if after:
                log.kv(self.logger, "downstream stages are now stale; rerun them with --force",
                       level=30, stages=after)

    # -- recording ---------------------------------------------------------
    def add_input(self, path, mode: str = "full") -> dict:
        h = provenance.file_hash(path, mode)
        self.inputs.append(h)
        log.kv(self.logger, "input", path=h["path"], sha256=h["sha256"][:16])
        return h

    def add_upstream(self, reader: "StageReader") -> None:
        self.upstream[reader.stage] = {
            "path": str(reader.path.resolve()),
            "finished": reader.provenance.get("finished"),
            "outputs_sha256": reader.provenance.get("outputs_sha256", {}),
        }
        if reader.stale:
            self.extra.setdefault("stale_upstream_allowed", {})[reader.stage] = reader.stale

    # -- outputs -----------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.tmp / name

    def save_array(self, name: str, arr: np.ndarray, meta: dict | None = None) -> Path:
        p = self.tmp / f"{name}.npy"
        np.save(p, arr, allow_pickle=False)
        self._sidecar(name, arr.shape, arr.dtype, meta)
        return p

    def create_array(self, name: str, shape, dtype, meta: dict | None = None) -> np.memmap:
        """Writable memmap for arrays built incrementally (bounded memory)."""
        mm = np.lib.format.open_memmap(self.tmp / f"{name}.npy", mode="w+",
                                       dtype=dtype, shape=tuple(shape))
        self._sidecar(name, shape, np.dtype(dtype), meta)
        return mm

    def _sidecar(self, name, shape, dtype, meta):
        write_json(self.tmp / f"{name}.json",
                   {"name": name, "shape": list(shape), "dtype": str(dtype),
                    **(meta or {})})

    def save_json(self, name: str, obj) -> Path:
        p = self.tmp / name
        write_json(p, obj)
        return p


class StageReader:
    """Read-only access to a completed stage directory."""

    def __init__(self, cfg: cfgmod.Config, stage: str, allow_stale: bool = False):
        self.stage = stage
        self.path = stage_dir(cfg, stage)
        if not (self.path / PROVENANCE).exists():
            raise StageMissingError(f"stage '{stage}' has no completed output at {self.path}")
        self.provenance = read_json(self.path / PROVENANCE)
        self.stale = stale_reasons(cfg, stage)
        if self.stale:
            todo = rerun_from(cfg, stage)
            msg = (f"stage '{stage}' is stale: " + "; ".join(self.stale) +
                   f". Rerun with --force: {', '.join(todo)}")
            if not allow_stale:
                raise StaleUpstreamError(msg)
            log.kv(log.get(stage), "using stale stage output (--allow-stale)", level=30,
                   reasons=self.stale)

    def array(self, name: str, mmap: bool = True) -> np.ndarray:
        return np.load(self.path / f"{name}.npy", mmap_mode="r" if mmap else None,
                       allow_pickle=False)

    def meta(self, name: str) -> dict:
        return read_json(self.path / f"{name}.json")

    def json(self, name: str):
        return read_json(self.path / name)
