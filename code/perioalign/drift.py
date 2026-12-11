from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .metric_core import Proportion, vector
from .values import integer, keys, obj, real


@dataclass(frozen=True)
class MonthTooth:
    month: int
    estimate: float
    reference: float | None
    positive: bool | None
    missed: bool | None
    walls: str | None

    @classmethod
    def read(cls, data: object) -> MonthTooth:
        row = obj(data, "monthly tooth")
        keys(row, set(cls.__dataclass_fields__), "monthly tooth")
        integer(row["month"], "month", 1)
        if real(row["estimate"], "depth") < 0:
            raise ValueError("negative estimate")
        values = [row[k] for k in ("positive", "missed", "walls", "reference")]
        if any(v is None for v in values) and not all(v is None for v in values):
            raise ValueError("reference classification must be complete or absent")
        if row["reference"] is not None:
            if real(row["reference"], "reference") < 0:
                raise ValueError("negative reference")
            if type(row["positive"]) is not bool or type(row["missed"]) is not bool:
                raise ValueError("invalid reference flags")
            if row["missed"] and not row["positive"]:
                raise ValueError("negative tooth marked as a miss")
            if row["walls"] not in ("one", "two", "three", "combined"):
                raise ValueError("invalid wall count")
        return cls(**row)


def stability(baseline: list[float], current: list[float], bins: int, pseudo: float) -> float:
    reference, sample = vector(baseline), vector(current)
    if bins < 2 or pseudo <= 0:
        raise ValueError("invalid distribution binning")
    internal = np.unique(np.quantile(reference, np.arange(1, bins) / bins))
    edges = np.r_[-np.inf, internal, np.inf]
    original = np.histogram(reference, edges)[0] + pseudo
    recent = np.histogram(sample, edges)[0] + pseudo
    original /= original.sum()
    recent /= recent.sum()
    return float(np.sum((recent - original) * np.log(recent / original)))


def monthly_report(path: Path, baseline: list[float], bins: int = 10) -> list[dict[str, Any]]:
    months: dict[int, list[MonthTooth]] = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = MonthTooth.read(json.loads(line))
            months[row.month].append(row)
    if not months:
        raise ValueError("empty monthly series")
    rows = []
    for month, panel in sorted(months.items()):
        score = stability(baseline, [r.estimate for r in panel], bins, 0.5)
        complete = all(i in months for i in range(month - 2, month + 1))
        history = [
            r
            for i in range(month - 2, month + 1)
            for r in months.get(i, [])
            if r.reference is not None
        ]
        errors = [abs(r.estimate - r.reference) for r in history if r.reference is not None]
        mae = float(np.mean(errors)) if complete and errors else None
        positive = [r for r in history if r.positive]
        missed = sum(
            bool(r.missed and r.reference is not None and r.reference >= 3 and r.walls == "three")
            for r in positive
        )
        fraction = Proportion(missed, len(positive)).fraction if complete else None
        rows.append(
            {
                "month": month,
                "stability": score,
                "stability_warning": score > 0.10,
                "rolling_mae_mm": mae,
                "depth_warning": mae > 0.85 if mae is not None else None,
                "rolling_reference": len(history) if complete else None,
                "high_risk_miss_fraction": fraction,
                "error_stop_criterion": mae > 1.00 if mae is not None else None,
                "miss_stop_criterion": fraction > 0.08 if fraction is not None else None,
            }
        )
    return rows
