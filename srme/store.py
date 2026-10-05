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


class StageExistsError(RuntimeError):
    pass


class StageMissingError(RuntimeError):
    pass


def stage_dir(cfg: cfgmod.Config, stage: str) -> Path:
    return Path(cfg.run.root) / cfg.run.name / stage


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
        for p in sorted(self.tmp.iterdir()):
            if p.is_file() and p.name not in (PROVENANCE, "stage.log"):
                outputs[p.name] = provenance.file_hash(p)["sha256"]
        replaced = None
        if self.final.exists():
            old = read_json(self.final / PROVENANCE) if (self.final / PROVENANCE).exists() else {}
            replaced = {"finished": old.get("finished"), "path": str(self.final)}
            log.kv(self.logger, "replacing existing stage output (--force)",
                   level=30, path=str(self.final))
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

    def __init__(self, cfg: cfgmod.Config, stage: str):
        self.stage = stage
        self.path = stage_dir(cfg, stage)
        if not (self.path / PROVENANCE).exists():
            raise StageMissingError(f"stage '{stage}' has no completed output at {self.path}")
        self.provenance = read_json(self.path / PROVENANCE)

    def array(self, name: str, mmap: bool = True) -> np.ndarray:
        return np.load(self.path / f"{name}.npy", mmap_mode="r" if mmap else None,
                       allow_pickle=False)

    def meta(self, name: str) -> dict:
        return read_json(self.path / f"{name}.json")

    def json(self, name: str):
        return read_json(self.path / name)
