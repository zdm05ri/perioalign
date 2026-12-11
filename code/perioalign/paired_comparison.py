from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .metric_core import auc, weighted_kappa
from .reference_panel import Geometry, Observation, observations
from .resampling import Indices, cluster_interval


@dataclass(frozen=True)
class MatchedTooth:
    first: Observation
    second: Observation
    reference: Geometry


def match_panel(
    first: list[Observation], second: list[Observation], window: str
) -> list[MatchedTooth]:
    def index(rows: list[Observation]) -> dict[tuple[str, str], Observation]:
        selected = {}
        for r in rows:
            if r.window != window:
                continue
            key = (r.patient, r.tooth)
            if key in selected:
                raise ValueError("repeated tooth in comparison arm")
            selected[key] = r
        return selected

    left, right = index(first), index(second)
    if not left or left.keys() != right.keys():
        raise ValueError("comparison arms need identical patient and tooth support")
    matched = []
    for key in sorted(left):
        a, b = left[key], right[key]
        if (a.site, a.kind, a.restored, a.ref) != (b.site, b.kind, b.restored, b.ref):
            raise ValueError("reference or case mix differs across comparison arms")
        if a.ref is not None:
            matched.append(MatchedTooth(a, b, a.ref))
    if not matched:
        raise ValueError("no reference teeth in common")
    return matched


def paired_report(
    first: Path, second: Path, window: str, repeats: int, seed: int
) -> dict[str, Any]:
    rows = match_panel(observations(first), observations(second), window)
    group = [r.first.patient for r in rows]
    a_depth = np.array([abs(r.first.estimate.depth - r.reference.depth) for r in rows])
    b_depth = np.array([abs(r.second.estimate.depth - r.reference.depth) for r in rows])
    a_width = np.array([abs(r.first.estimate.width - r.reference.width) for r in rows])
    b_width = np.array([abs(r.second.estimate.width - r.reference.width) for r in rows])
    graded = np.array([r.reference.walls != "combined" for r in rows])
    a_wall = np.array([int(r.first.estimate.walls == r.reference.walls) for r in rows])
    b_wall = np.array([int(r.second.estimate.walls == r.reference.walls) for r in rows])
    truth = np.array([r.reference.furcation for r in rows])
    a_probability = np.array([r.first.probability for r in rows])
    b_probability = np.array([r.second.probability for r in rows])
    plan = np.array([r.reference.plan for r in rows])
    a_plan = np.array([r.first.estimate.plan for r in rows])
    b_plan = np.array([r.second.estimate.plan for r in rows])

    def auc_difference(idx: Indices) -> float | None:
        if np.unique(truth[idx]).size < 2:
            return None
        return auc(truth[idx], b_probability[idx]) - auc(truth[idx], a_probability[idx])

    def plan_difference(idx: Indices) -> float | None:
        first_k = weighted_kappa(plan[idx], a_plan[idx], 3, power=2)
        second_k = weighted_kappa(plan[idx], b_plan[idx], 3, power=2)
        if first_k is None or second_k is None:
            return None
        return second_k - first_k

    operators = {
        "depth_mae_mm": lambda i: float((b_depth[i] - a_depth[i]).mean()),
        "width_mae_mm": lambda i: float((b_width[i] - a_width[i]).mean()),
        "wall_accuracy": lambda i: (
            float((b_wall[i] - a_wall[i])[graded[i]].mean()) if graded[i].any() else None
        ),
        "furcation_auc": auc_difference,
        "plan_kappa": plan_difference,
    }
    result = {}
    for name, function in operators.items():
        interval = cluster_interval(group, function, repeats, seed)
        result[name] = {
            "second_minus_first": function(np.arange(len(rows))),
            "patient_interval": asdict(interval) if interval is not None else None,
        }
    return {"matched_reference_teeth": len(rows), "patients": len(set(group)), "endpoints": result}
