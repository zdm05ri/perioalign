from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any

from .eligibility import boolean
from .metric_core import Confusion, auc, weighted_kappa
from .reference_panel import Geometry
from .values import keys, obj, real, string

ARMS = ("unaided", "assisted", "map")


@dataclass(frozen=True)
class Reading:
    reader: str
    tooth: str
    arm: str
    specialty: str
    reference: Geometry
    estimate: Geometry
    probability: float
    graft: float
    reference_graft: float
    regenerate: bool
    reference_regenerate: bool
    minutes: float

    @classmethod
    def read(cls, value: object) -> Reading:
        data = obj(value, "reading")
        keys(data, set(cls.__dataclass_fields__), "reading")
        for field in ("reader", "tooth", "arm", "specialty"):
            string(data[field], field)
        if data["arm"] not in ARMS:
            raise ValueError("unknown reading condition")
        if data["specialty"] not in ("periodontology", "radiology", "general"):
            raise ValueError("unknown reader specialty")
        for field in ("graft", "reference_graft", "minutes", "probability"):
            if real(data[field], field) < 0:
                raise ValueError("negative measurement")
        if data["probability"] > 1:
            raise ValueError("probability exceeds one")
        for field in ("reference", "estimate"):
            data[field] = Geometry.read(data[field])
        for field in ("regenerate", "reference_regenerate"):
            boolean(data[field], field)
        return cls(**data)


def reader_metrics(rows: list[Reading]) -> dict[str, float | None]:
    matrix = Confusion.count([r.reference_regenerate for r in rows], [r.regenerate for r in rows])
    graded = [r for r in rows if r.reference.walls != "combined"]
    involvement = [r.reference.furcation for r in rows]
    return {
        "depth_mae_mm": mean(abs(r.reference.depth - r.estimate.depth) for r in rows),
        "width_mae_mm": mean(abs(r.reference.width - r.estimate.width) for r in rows),
        "walls_correct": (
            mean(r.reference.walls == r.estimate.walls for r in graded) if graded else None
        ),
        "furcation_auc": (
            auc(involvement, [r.probability for r in rows]) if len(set(involvement)) == 2 else None
        ),
        "graft_mae_cm3": mean(abs(r.reference_graft - r.graft) for r in rows),
        "plan_kappa": weighted_kappa(
            [r.reference.plan for r in rows], [r.estimate.plan for r in rows], 3, power=2
        ),
        "overcalls": matrix.fp,
        "undercalls": matrix.fn,
        "median_minutes": median(r.minutes for r in rows),
    }


def crossed_report(path: Path) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[Reading]] = defaultdict(list)
    teeth = set()
    specialties: dict[str, str] = {}
    references: dict[str, tuple[Geometry, float, bool]] = {}
    cells = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            r = Reading.read(json.loads(line))
            cell = (r.reader, r.arm, r.tooth)
            if cell in cells:
                raise ValueError("duplicate reading")
            cells.add(cell)
            if specialties.setdefault(r.reader, r.specialty) != r.specialty:
                raise ValueError("inconsistent reader specialty")
            reference = (r.reference, r.reference_graft, r.reference_regenerate)
            if references.setdefault(r.tooth, reference) != reference:
                raise ValueError("reader reference differs across arms")
            groups[(r.reader, r.arm)].append(r)
            teeth.add(r.tooth)
    if not cells or len(cells) != len(specialties) * len(teeth) * len(ARMS):
        raise ValueError("reader design must be fully crossed")
    arms: dict[str, Any] = {}
    for arm in ARMS:
        per_reader = [reader_metrics(groups[(reader, arm)]) for reader in specialties]
        summary = {}
        for metric in per_reader[0]:
            values = [v for r in per_reader if (v := r[metric]) is not None]
            summary[metric] = {
                "reader_mean": mean(values) if values else None,
                "estimable": len(values),
            }
        arms[arm] = summary
    kappa = [arms[a]["plan_kappa"]["reader_mean"] for a in ARMS]
    advantage = kappa[1] - max(kappa[0], kappa[2]) if all(k is not None for k in kappa) else None
    return {
        "teeth": len(teeth),
        "readers": len(specialties),
        "readings": len(cells),
        "arms": arms,
        "assisted_kappa_over_best_single": advantage,
    }
