from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .accrual import reference_eligible, wall_target
from .metric_core import auc, mean_absolute_error, weighted_kappa
from .resampling import Indices, cluster_interval
from .values import integer, keys, obj, real, string


@dataclass(frozen=True)
class Geometry:
    depth: float
    width: float
    walls: str
    furcation: int
    plan: int

    @classmethod
    def read(cls, value: object) -> Geometry:
        data = obj(value, "reference")
        adjudicated = data.pop("wall_class", None)
        keys(data, {"depth", "width", "walls", "furcation", "plan"}, "geometry")
        depth, width = real(data["depth"], "depth"), real(data["width"], "width")
        walls = string(data["walls"], "walls")
        if min(depth, width) < 0 or walls not in ("one", "two", "three", "combined"):
            raise ValueError("invalid geometry")
        furcation = integer(data["furcation"], "furcation")
        plan = integer(data["plan"], "plan")
        if furcation > 1 or plan > 2:
            raise ValueError("invalid binary involvement or plan tercile")
        return cls(depth, width, wall_target(walls, adjudicated) or "combined", furcation, plan)


@dataclass(frozen=True)
class Observation:
    patient: str
    tooth: str
    site: str
    window: str
    kind: str
    restored: bool
    ref: Geometry | None
    estimate: Geometry
    probability: float
    scale: float

    @classmethod
    def read(cls, value: object) -> Observation:
        row = obj(value, "observation")
        keys(
            row,
            {
                "patient",
                "tooth",
                "site",
                "window",
                "kind",
                "restored",
                "reference",
                "estimate",
                "furcation_probability",
                "depth_scale",
            },
            "observation",
        )
        site, window = string(row["site"], "site"), string(row["window"], "window")
        kind = string(row["kind"], "kind")
        if kind not in ("molar", "premolar", "anterior"):
            raise ValueError("unknown tooth type")
        sites = {"held_out": "ABCD", "later": "BC", "silent": "ABD", "calibration": "ABCD"}
        if window not in sites or site not in tuple(sites[window]):
            raise ValueError("unexpected site for evaluation tier")
        if not isinstance(row["restored"], bool):
            raise ValueError("restoration indicator must be boolean")
        probability = real(row["furcation_probability"], "furcation probability")
        scale = real(row["depth_scale"], "depth scale")
        if not 0 <= probability <= 1 or scale <= 0:
            raise ValueError("invalid probability or interval scale")
        raw_ref = row["reference"]
        if isinstance(raw_ref, dict) and "source" in raw_ref:
            fields = {"source", "days", "geometry"}
            tier = window
            if window == "calibration":
                fields.add("tier")
                tier = string(raw_ref.get("tier"), "calibration reference tier")
                if tier not in ("held_out", "later", "silent"):
                    raise ValueError("unknown calibration reference tier")
            keys(raw_ref, fields, "linked geometry")
            source = string(raw_ref["source"], "reference source")
            days = integer(raw_ref["days"], "days to reference")
            raw_ref = raw_ref["geometry"] if reference_eligible(tier, source, days) else None
        ref = Geometry.read(raw_ref) if raw_ref is not None else None
        return cls(
            string(row["patient"], "patient"),
            string(row["tooth"], "tooth"),
            site,
            window,
            kind,
            row["restored"],
            ref,
            Geometry.read(row["estimate"]),
            probability,
            scale,
        )


def observations(path: Path) -> list[Observation]:
    result = []
    patients: dict[str, tuple[str, str]] = {}
    teeth = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            item = Observation.read(json.loads(line))
            scope = item.site, item.window
            if patients.setdefault(item.patient, scope) != scope:
                raise ValueError("patient crosses calibration or evaluation scopes")
            key = item.patient, item.tooth
            if key in teeth:
                raise ValueError("duplicate evaluation tooth")
            teeth.add(key)
            result.append(item)
    if not result:
        raise ValueError("empty evaluation panel")
    return result


def summarize_geometry(rows: Sequence[Observation], repeats: int, seed: int) -> dict[str, object]:
    known = [(r, r.ref) for r in rows if r.ref is not None]
    report: dict[str, object] = {
        "mapped_teeth": len(rows),
        "reference_teeth": len(known),
        "patients": len({r.patient for r in rows}),
    }
    if not known:
        return report
    sample = [r for r, ref in known]
    refs = [ref for r, ref in known]
    groups = [r.patient for r in sample]
    ref_depth = np.array([r.depth for r in refs])
    est_depth = np.array([r.estimate.depth for r in sample])
    ref_width = np.array([r.width for r in refs])
    est_width = np.array([r.estimate.width for r in sample])
    correct = np.array([r.estimate.walls == ref.walls for r, ref in known], dtype=float)
    graded = np.array([r.walls != "combined" for r in refs])
    report["wall_reference_teeth"] = int(graded.sum())
    plan = np.array([r.plan for r in refs])
    est_plan = np.array([r.estimate.plan for r in sample])
    truth = np.array([r.furcation for r in refs])
    probability = np.array([r.probability for r in sample])

    def furcation(index: Indices) -> float | None:
        if np.unique(truth[index]).size < 2:
            return None
        return auc(truth[index], probability[index])

    metrics: dict[str, Callable[[Indices], float | None]] = {
        "depth_mae_mm": lambda i: mean_absolute_error(ref_depth[i], est_depth[i]),
        "width_mae_mm": lambda i: mean_absolute_error(ref_width[i], est_width[i]),
        "wall_accuracy": lambda i: float(correct[i][graded[i]].mean()) if graded[i].any() else None,
        "furcation_auc": furcation,
        "plan_weighted_kappa": lambda i: weighted_kappa(plan[i], est_plan[i], 3, power=2),
    }
    index = np.arange(len(known))
    for name, metric in metrics.items():
        ci = cluster_interval(groups, metric, repeats, seed)
        report[name] = {"value": metric(index), "patient_interval": asdict(ci) if ci else None}
    return report


def panels(rows: list[Observation], repeats: int, seed: int) -> dict[str, Any]:
    groups: dict[str, list[Observation]] = defaultdict(list)
    for row in rows:
        if row.window == "calibration":
            continue
        bases = (
            row.window,
            f"{row.window}/site/{row.site}",
            f"{row.window}/type/{row.kind}",
            f"{row.window}/restored/{int(row.restored)}",
        )
        for key in bases:
            groups[key].append(row)
    return {
        group: summarize_geometry(values, repeats, seed) for group, values in sorted(groups.items())
    }
