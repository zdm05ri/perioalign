from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .eligibility import boolean
from .metric_core import Confusion, Proportion
from .values import keys, obj, real, string

DISPOSITIONS = ("regenerative", "chart_review", "maintenance", "cbct")


@dataclass(frozen=True)
class ArchivedPlan:
    key: str
    score: float
    width: float
    agreement: bool
    documented_action: str
    operated: bool | None
    reference_positive: bool | None

    @classmethod
    def read(cls, value: object) -> ArchivedPlan:
        row = obj(value, "archived plan")
        keys(row, set(cls.__dataclass_fields__), "archived plan")
        score = real(row["score"], "regeneration probability")
        if not 0 <= score <= 1:
            raise ValueError("invalid regeneration probability")
        width = real(row["width"], "depth interval width")
        if width < 0 or row["documented_action"] not in DISPOSITIONS:
            raise ValueError("invalid interval or action")
        for name in ("operated", "reference_positive"):
            if row[name] is not None:
                boolean(row[name], name)
        return cls(
            string(row["key"], "case"),
            score,
            width,
            boolean(row["agreement"], "agreement"),
            row["documented_action"],
            row["operated"],
            row["reference_positive"],
        )

    def follows_rule(self) -> bool:
        actual = self.documented_action
        if self.width > 3:
            return actual == "cbct"
        if self.score < 0.20:
            return actual == "maintenance"
        if self.agreement:
            return actual == "regenerative"
        return actual == "chart_review"


def plan_report(path: Path, thresholds: list[float]) -> dict[str, Any]:
    if not thresholds or any(not 0 < t < 1 for t in thresholds):
        raise ValueError("net-benefit thresholds must lie strictly inside the unit interval")
    rows = []
    keys_seen = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            r = ArchivedPlan.read(json.loads(line))
            if r.key in keys_seen:
                raise ValueError("duplicate plan")
            keys_seen.add(r.key)
            rows.append(r)
    if not rows:
        raise ValueError("empty planning window")
    reference = [r for r in rows if r.reference_positive is not None]
    actual = [r for r in reference if r.operated is not None]
    decisions = []
    for threshold in thresholds:
        benefit = None
        if reference:
            score_based = Confusion.count(
                [bool(r.reference_positive) for r in reference],
                [r.score >= threshold for r in reference],
            )
            benefit = score_based.benefit(threshold)
        decisions.append(
            {
                "threshold": threshold,
                "eligible_reference_cases": len(reference),
                "score_policy_net_benefit": benefit,
            }
        )
    observed = None
    if actual:
        confusion = Confusion.count(
            [bool(r.reference_positive) for r in actual], [bool(r.operated) for r in actual]
        )
        observed = confusion.benefit(0.20)
    return {
        "cases": len(rows),
        "documented_actions": dict(Counter(r.documented_action for r in rows)),
        "matches_fixed_rule": Proportion(sum(r.follows_rule() for r in rows), len(rows)).summary(),
        "reference_cases_with_observed_action": len(actual),
        "observed_net_benefit": observed,
        "threshold_curve": decisions,
    }
