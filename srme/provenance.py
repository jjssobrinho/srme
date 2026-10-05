"""Provenance records: input hashes, full config, code version, timestamps."""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
MIB = 1 << 20


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def file_hash(path, mode: str = "full") -> dict:
    path = Path(path)
    st = path.stat()
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        if mode == "full":
            for chunk in iter(lambda: fh.read(8 * MIB), b""):
                h.update(chunk)
        elif mode == "fast":
            h.update(fh.read(MIB))
            if st.st_size > MIB:
                fh.seek(max(MIB, st.st_size - MIB))
                h.update(fh.read(MIB))
            h.update(str(st.st_size).encode())
        else:
            raise ValueError(mode)
    return {"path": str(path.resolve()), "size": st.st_size,
            "mtime": _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc)
            .isoformat(timespec="seconds"),
            "hash_mode": mode, "sha256": h.hexdigest()}


def code_version() -> dict:
    """Git commit (+dirty flag) when available, plus a hash of the package sources."""
    h = hashlib.sha256()
    for p in sorted(PKG_DIR.rglob("*.py")):
        h.update(str(p.relative_to(PKG_DIR)).encode())
        h.update(p.read_bytes())
    info = {"source_sha256": h.hexdigest()}
    try:
        root = PKG_DIR.parent
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5)
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                                    "--", "srme"], capture_output=True, text=True,
                                   timeout=5)
            info["git_dirty"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    from . import __version__
    info["package_version"] = __version__
    return info


def environment() -> dict:
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "platform": platform.platform(), "host": socket.gethostname(),
            "argv": sys.argv, "cwd": os.getcwd(),
            "threads": {k: os.environ.get(k) for k in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
