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
           clip: float, xlabel: str, title: str, tlim=None, dpi: int = 110,
           clips: dict | None = None) -> None:
    """Side-by-side wiggle-free density panels, data[x, t], shared clip and axes.
    ``clips`` {panel name: clip} overrides the common clip for named panels only
    (e.g. a difference panel); the override is shown in the panel title."""
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n + 0.6, 6.5), sharey=True, squeeze=False)
    ext = [x[0], x[-1], t[-1], t[0]]
    for ax, (name, d) in zip(axes[0], items):
        c = (clips or {}).get(name, clip)
        ax.imshow(np.asarray(d).T, aspect="auto", cmap="gray_r", vmin=-c, vmax=c,
                  extent=ext, interpolation="bilinear")
        ax.set_title(name if c == clip else f"{name}\n(own clip ±{c:.3g})", fontsize=9)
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


def metric_maps(path, maps: dict, tbins, obins, title: str, dpi: int = 110) -> None:
    """Grid: rows = models, columns = metrics; each cell a (time bin x offset bin) map
    with the value printed. maps[model][metric] -> [ntime, noff]."""
    spec = {"error_ratio": ("rms(E)/rms(mult)", "viridis", 0.0, 1.0),
            "leak_corr": ("corr(E, gh)", "RdBu_r", -0.5, 0.5),
            "amp_ratio": ("rms(M)/rms(mult)", "RdBu_r", 0.5, 1.5),
            "ls_gain": ("LS gain <M,mult>/<mult,mult>", "RdBu_r", 0.5, 1.5)}
    models = list(maps)
    fig, axes = plt.subplots(len(models), len(spec), figsize=(3.4 * len(spec), 2.4 * len(models) + 0.8),
                             squeeze=False)
    ylab = [f"{a:.2f}-{b:.2f}" for a, b in tbins]
    xlab = [f"{a:.0f}-{b:.0f}" for a, b in obins]
    for i, mod in enumerate(models):
        for j, (key, (lab, cmap, lo, hi)) in enumerate(spec.items()):
            ax = axes[i, j]
            v = np.asarray(maps[mod][key], float)
            ax.imshow(v, aspect="auto", cmap=cmap, vmin=lo, vmax=hi, origin="upper")
            for (r, c), val in np.ndenumerate(v):
                if np.isfinite(val):
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=6)
            ax.set_xticks(range(len(xlab)), xlab, fontsize=6, rotation=45)
            ax.set_yticks(range(len(ylab)), ylab, fontsize=6)
            ax.set_title(f"{mod}\n{lab}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def metric_curves(path, curves: dict, tcent, ocent, title: str, dpi: int = 110) -> None:
    """2 x 4: each metric vs time (all offsets) and vs offset (all times), one line per
    model. curves[model][metric] -> (vs_time [nt], vs_offset [no])."""
    keys = [("error_ratio", "rms(E)/rms(mult)", None), ("leak_corr", "corr(E, gh)", 0.0),
            ("amp_ratio", "rms(M)/rms(mult)", 1.0), ("ls_gain", "LS gain", 1.0)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), squeeze=False)
    for j, (k, lab, ref) in enumerate(keys):
        for row, (x, xl) in enumerate(((tcent, "time (s)"), (ocent, "offset (m)"))):
            ax = axes[row, j]
            for mod, c in curves.items():
                ax.plot(x, c[k][row], marker="o", ms=3, lw=1.2, label=mod)
            if ref is not None:
                ax.axhline(ref, color="k", lw=0.8, ls=":")
            ax.set_xlabel(xl, fontsize=8)
            ax.set_title(lab, fontsize=9)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
