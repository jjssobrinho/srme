"""QC figures (matplotlib, Agg). Compared panels always share one clip."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def common_clip(arrays, percentile: float = 99.0) -> float:
    """Clip from the first array (the input, fs): the same value is used for all panels."""
    a = np.abs(np.asarray(arrays[0], float))
    c = float(np.percentile(a[a > 0], percentile)) if np.any(a > 0) else 1.0
    return c if c > 0 else 1.0


def panels(path, items: list[tuple[str, np.ndarray]], x: np.ndarray, t: np.ndarray,
           clip: float, xlabel: str, title: str, tlim=None, dpi: int = 110) -> None:
    """Side-by-side wiggle-free density panels, data[x, t], shared clip and axes."""
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n + 0.6, 6.5), sharey=True, squeeze=False)
    ext = [x[0], x[-1], t[-1], t[0]]
    for ax, (name, d) in zip(axes[0], items):
        ax.imshow(np.asarray(d).T, aspect="auto", cmap="gray_r", vmin=-clip, vmax=clip,
                  extent=ext, interpolation="bilinear")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=7)
        if tlim:
            ax.set_ylim(tlim[1], tlim[0])
    axes[0, 0].set_ylabel("time (s)")
    fig.suptitle(f"{title}   (common clip ±{clip:.3g})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def spectra(path, items: list[tuple[str, np.ndarray]], dt: float, title: str,
            fmax: float = 80.0, dpi: int = 110) -> None:
    """Average amplitude spectra (dB re. max of the first item) of muted traces [n, nt]."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ref = None
    for name, d in items:
        d = np.asarray(d, float).reshape(-1, np.shape(d)[-1])
        f = np.fft.rfftfreq(d.shape[-1], dt)
        A = np.sqrt(np.mean(np.abs(np.fft.rfft(d, axis=-1)) ** 2, axis=0))
        if ref is None:
            ref = A.max() if A.max() > 0 else 1.0
        sel = f <= fmax
        ax.plot(f[sel], 20 * np.log10(np.maximum(A[sel] / ref, 1e-6)), label=name, lw=1.2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("dB")
    ax.set_ylim(-60, 5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def per_shot(path, x: np.ndarray, curves: list[tuple[str, np.ndarray]], ylabel: str,
             title: str, edges: tuple[float, float] | None = None, dpi: int = 110) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, y in curves:
        ax.plot(x, y, label=name, lw=1.2)
    if edges:
        for e in edges:
            ax.axvline(e, color="k", ls=":", lw=0.8)
    ax.set_xlabel("source x (m)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
