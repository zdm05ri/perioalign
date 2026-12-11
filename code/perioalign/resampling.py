from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Indices = NDArray[np.int64]


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    requested: int
    estimable: int
    clusters: int


def cluster_interval(
    groups: Sequence[str],
    statistic: Callable[[Indices], float | None],
    repeats: int,
    seed: int,
    confidence: float = 0.95,
) -> Interval | None:
    if repeats < 2 or not 0 < confidence < 1:
        raise ValueError("invalid resampling settings")
    table: dict[str, list[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        table[group].append(i)
    if not table:
        raise ValueError("no observations")
    all_indices = np.arange(len(groups), dtype=np.int64)
    observed = statistic(all_indices)
    if observed is None or len(table) < 2:
        return None
    clusters = [np.array(v, dtype=np.int64) for v in table.values()]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        draws = rng.integers(0, len(clusters), size=len(clusters))
        sample = np.concatenate([clusters[k] for k in draws])
        value = statistic(sample)
        if value is not None and np.isfinite(value):
            estimates.append(value)
    if len(estimates) < 2:
        return None
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(estimates, [tail, 1 - tail])
    return Interval(observed, float(lo), float(hi), repeats, len(estimates), len(clusters))
