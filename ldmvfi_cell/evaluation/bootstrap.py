from collections import defaultdict
from collections.abc import Iterable

import numpy as np


def paired_cluster_bootstrap(
    rows: Iterable[dict[str, object]],
    *,
    cluster_key: str,
    method_key: str,
    value_key: str,
    reference_method: str,
    compare_method: str,
    n_boot: int = 20000,
    seed: int = 23,
    alpha: float = 0.05,
) -> dict[str, float]:
    by_cluster: dict[object, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_cluster[row[cluster_key]][row[method_key]].append(float(row[value_key]))

    diffs = []
    clusters = []
    for cluster, values in by_cluster.items():
        if reference_method in values and compare_method in values:
            ref = np.mean(values[reference_method])
            cmp = np.mean(values[compare_method])
            diffs.append(ref - cmp)
            clusters.append(cluster)
    if not diffs:
        raise ValueError(f"No paired clusters for {reference_method} vs {compare_method}")

    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_clusters": len(clusters),
    }
