from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


def vector(values: Iterable[float]) -> Vector:
    result = np.asarray(tuple(values), dtype=np.float64)
    if result.ndim != 1 or not len(result):
        raise ValueError("expected a nonempty vector")
    if not np.isfinite(result).all():
        raise ValueError("nonfinite measurement")
    return result


def pairs(first: Iterable[float], second: Iterable[float]) -> tuple[Vector, Vector]:
    left, right = vector(first), vector(second)
    if left.shape != right.shape:
        raise ValueError("paired endpoints have different lengths")
    return left, right


def binary(values: Vector) -> Vector:
    if not np.isin(values, (0, 1)).all():
        raise ValueError("binary endpoint outside {0,1}")
    return values


def probabilities(values: Vector) -> Vector:
    if min(values) < 0 or max(values) > 1:
        raise ValueError("probability outside unit interval")
    return values


def mean_absolute_error(reference: Iterable[float], estimate: Iterable[float]) -> float:
    ref, est = pairs(reference, estimate)
    return float(np.abs(ref - est).mean())


def accuracy(reference: Iterable[float], estimate: Iterable[float]) -> float:
    ref, est = pairs(reference, estimate)
    return float((ref == est).mean())


def auc(reference: Iterable[float], scores: Iterable[float]) -> float:
    ref, est = pairs(reference, scores)
    binary(ref)
    positives = int(ref.sum())
    negatives = len(ref) - positives
    if min(positives, negatives) == 0:
        raise ValueError("AUC needs both reference classes")
    order = np.argsort(est, kind="stable")
    ordered = est[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1, len(ref)]
    ranks = np.repeat((boundaries[:-1] + boundaries[1:] + 1) / 2, np.diff(boundaries))
    rank_sum = ranks[ref[order] == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def weighted_kappa(
    reference: Iterable[float], estimate: Iterable[float], levels: int, power: int = 1
) -> float | None:
    ref, est = pairs(reference, estimate)
    if levels < 2 or power not in (1, 2):
        raise ValueError("invalid ordered agreement scale")
    if not np.isin(ref, range(levels)).all() or not np.isin(est, range(levels)).all():
        raise ValueError("plan outside ordered scale")
    table = np.zeros((levels, levels), dtype=float)
    np.add.at(table, (ref.astype(int), est.astype(int)), 1)
    table /= len(ref)
    marginal = np.outer(table.sum(axis=1), table.sum(axis=0))
    distances = np.abs(np.arange(levels)[:, None] - np.arange(levels)[None, :]) ** power
    expected = float((distances * marginal).sum())
    if expected == 0:
        return None
    return float(1 - (table * distances).sum() / expected)


@dataclass(frozen=True)
class Proportion:
    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        if not 0 <= self.numerator <= self.denominator:
            raise ValueError("invalid proportion counts")

    @property
    def fraction(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None

    def wilson(self, confidence: float = 0.95) -> tuple[float, float] | None:
        if not 0 < confidence < 1:
            raise ValueError("confidence must be within the unit interval")
        p = self.fraction
        if p is None:
            return None
        n = self.denominator
        z = NormalDist().inv_cdf((1 + confidence) / 2)
        divisor = 1 + z**2 / n
        mid = (p + z**2 / (2 * n)) / divisor
        half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n * n)) / divisor
        return max(0, mid - half), min(1, mid + half)

    def summary(self) -> dict[str, object]:
        return {
            "numerator": self.numerator,
            "denominator": self.denominator,
            "fraction": self.fraction,
            "wilson95": self.wilson(),
        }


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    def __post_init__(self) -> None:
        if min(self.tp, self.fp, self.tn, self.fn) < 0:
            raise ValueError("negative confusion counts")

    @classmethod
    def count(cls, reference: Iterable[float], decision: Iterable[float]) -> Confusion:
        ref, dec = pairs(reference, decision)
        binary(ref)
        binary(dec)
        return cls(
            int(((ref == 1) & (dec == 1)).sum()),
            int(((ref == 0) & (dec == 1)).sum()),
            int(((ref == 0) & (dec == 0)).sum()),
            int(((ref == 1) & (dec == 0)).sum()),
        )

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def rates(self) -> dict[str, Proportion]:
        return {
            "sensitivity": Proportion(self.tp, self.tp + self.fn),
            "specificity": Proportion(self.tn, self.tn + self.fp),
            "ppv": Proportion(self.tp, self.tp + self.fp),
            "npv": Proportion(self.tn, self.tn + self.fn),
            "prevalence": Proportion(self.tp + self.fn, self.total),
            "false_negative_rate": Proportion(self.fn, self.tp + self.fn),
        }

    def benefit(self, threshold: float) -> dict[str, float]:
        if not 0 < threshold < 1 or self.total == 0:
            raise ValueError("net benefit requires a valid threshold and cases")
        odds = threshold / (1 - threshold)
        all_positive = self.tp + self.fn
        all_negative = self.tn + self.fp
        guided = (self.tp - odds * self.fp) / self.total
        treat_all = (all_positive - odds * all_negative) / self.total
        return {
            "guided": guided,
            "all": treat_all,
            "none": 0.0,
            "gain_over_all": guided - treat_all,
        }


def dice(reference: Sequence[bool], estimate: Sequence[bool]) -> float | None:
    ref, est = pairs(reference, estimate)
    binary(ref)
    binary(est)
    size = ref.sum() + est.sum()
    return float(2 * np.dot(ref, est) / size) if size else None
