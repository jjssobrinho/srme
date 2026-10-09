"""Paired comparison of candidates on the same shots, with moving-block bootstrap
intervals (neighbouring shots share multiples, so blocks of consecutive shots are
resampled). Metrics are functions of summed per-shot sums (ratios of sums), so any
QC quantity built that way can be compared.
"""

from __future__ import annotations

import numpy as np


def block_indices(n: int, block: int, rng) -> np.ndarray:
    """Moving-block bootstrap: random blocks of consecutive positions, total length n."""
    block = max(1, min(block, n))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s0, s0 + block) for s0 in starts])[:n]


def bootstrap_diffs(per_shot: dict, labels: list[str], baseline: str, metrics: dict,
                    n_boot: int = 2000, block: int = 20, seed: int = 0) -> dict:
    """Differences candidate - baseline of every metric, with 95 % intervals.

    per_shot[label][key] -> [n] per-shot sums (shots in line order); metrics[name] is a
    function of a dict {key: summed value} returning a float. The same resampled shots
    are used for every candidate and metric."""
    if baseline not in labels:
        raise ValueError(f"baseline '{baseline}' is not a compared candidate")
    n = len(next(iter(per_shot[baseline].values())))
    rng = np.random.default_rng(seed)
    boots = [block_indices(n, block, rng) for _ in range(n_boot)]

    def evaluate(lab, sel):
        sums = {k: float(v[sel].sum()) for k, v in per_shot[lab].items()}
        return {m: fn(sums) for m, fn in metrics.items()}

    full = np.arange(n)
    base = evaluate(baseline, full)
    base_b = [evaluate(baseline, b) for b in boots]
    rows = []
    for lab in labels:
        if lab == baseline:
            continue
        val = evaluate(lab, full)
        row = {"candidate": lab}
        boot = [evaluate(lab, b) for b in boots]
        for m in metrics:
            d = np.array([x[m] - y[m] for x, y in zip(boot, base_b)])
            ci = np.nanpercentile(d, [2.5, 97.5]).tolist()
            row[m] = {"value": val[m], "baseline": base[m], "diff": val[m] - base[m], "ci": ci,
                      "significant": bool(ci[0] > 0 or ci[1] < 0)}
        rows.append(row)
    return {"baseline": baseline, "n_shots": int(n), "n_boot": int(n_boot),
            "block_shots": int(block), "rows": rows}
