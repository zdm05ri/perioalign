from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .metric_core import Proportion, Vector, binary, pairs, probabilities, vector


@dataclass(frozen=True)
class ReliabilityBin:
    left: float
    right: float
    teeth: int
    positives: int
    predicted: float | None

    @property
    def contribution(self) -> float:
        if self.predicted is None:
            return 0.0
        return abs(self.positives - self.teeth * self.predicted)


@dataclass(frozen=True)
class Reliability:
    bins: tuple[ReliabilityBin, ...]
    brier: float

    @property
    def ece(self) -> float:
        return sum(row.contribution for row in self.bins) / sum(row.teeth for row in self.bins)


def reliability(
    reference: Iterable[float], estimate: Iterable[float], bins: int = 10
) -> Reliability:
    ref, prob = pairs(reference, estimate)
    binary(ref)
    probabilities(prob)
    if bins < 1:
        raise ValueError("bin count must be positive")
    index = np.minimum((prob * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = index == i
        count = int(mask.sum())
        rows.append(
            ReliabilityBin(
                i / bins,
                (i + 1) / bins,
                count,
                int(ref[mask].sum()),
                float(prob[mask].mean()) if count else None,
            )
        )
    return Reliability(tuple(rows), float(((prob - ref) ** 2).mean()))


@dataclass(frozen=True)
class Temperature:
    inverse: float

    @classmethod
    def fit(
        cls,
        logits: Iterable[float],
        labels: Iterable[float],
        lower: float = 0.01,
        upper: float = 100.0,
    ) -> Temperature:
        scores, ref = pairs(logits, labels)
        binary(ref)
        if np.unique(ref).size < 2:
            raise ValueError("temperature fitting needs both classes")
        if not 0 < lower < upper:
            raise ValueError("invalid inverse temperature bounds")
        for _ in range(64):
            mid = (lower + upper) / 2
            p = np.exp(-np.logaddexp(0.0, -mid * scores))
            gradient = float(np.dot(scores, p - ref))
            if gradient > 0:
                upper = mid
            else:
                lower = mid
        return cls((lower + upper) / 2)

    def transform(self, logits: Iterable[float]) -> Vector:
        return np.exp(-np.logaddexp(0.0, -self.inverse * vector(logits)))


@dataclass(frozen=True)
class DepthInterval:
    radius: float
    coverage: float
    count: int

    @classmethod
    def calibrate(
        cls,
        reference: Iterable[float],
        estimates: Iterable[float],
        scale: Iterable[float],
        coverage: float = 0.9,
    ) -> DepthInterval:
        ref, pred = pairs(reference, estimates)
        local = vector(scale)
        if local.shape != pred.shape or (local <= 0).any() or not 0 < coverage < 1:
            raise ValueError("invalid calibration scale or coverage")
        residual = np.abs(ref - pred) / local
        rank = math.ceil((len(ref) + 1) * coverage)
        if rank > len(ref):
            raise ValueError("calibration sample too small for a finite interval")
        return cls(float(np.partition(residual, rank - 1)[rank - 1]), coverage, len(ref))

    def bounds(self, estimate: Iterable[float], scale: Iterable[float]) -> tuple[Vector, Vector]:
        location, local = pairs(estimate, scale)
        if (local <= 0).any() or (location < 0).any():
            raise ValueError("depth must be nonnegative and scale must be positive")
        width = self.radius * local
        return np.maximum(0.0, location - width), location + width


def interval_audit(
    reference: Iterable[float],
    estimate: Iterable[float],
    low: Iterable[float],
    high: Iterable[float],
    limit: float = 3.0,
    error_cut: float = 1.5,
) -> dict[str, object]:
    ref, pred = pairs(reference, estimate)
    lower, upper = pairs(low, high)
    if ref.shape != lower.shape or (lower > upper).any():
        raise ValueError("invalid interval pairing")
    widths = upper - lower
    abstain = widths > limit
    large = np.abs(ref - pred) > error_cut
    covered = (ref >= lower) & (ref <= upper)
    return {
        "nominal_units": "mm",
        "coverage": Proportion(int(covered.sum()), len(ref)).summary(),
        "mean_width": float(widths.mean()),
        "abstained": Proportion(int(abstain.sum()), len(ref)).summary(),
        "large_errors_flagged": Proportion(
            int((large & abstain).sum()), int(large.sum())
        ).summary(),
        "retained_mae": (
            float(np.abs(ref[~abstain] - pred[~abstain]).mean()) if not abstain.all() else None
        ),
    }
