from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .metric_core import Proportion
from .values import integer, keys, obj, real, sequence, string


def boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True)
class BaselineTooth:
    key: str
    kind: str
    walls: str
    furcation: bool
    perforation: bool
    restored: bool
    depth: float

    @classmethod
    def read(cls, value: object) -> BaselineTooth:
        row = obj(value, "baseline tooth")
        keys(row, set(cls.__dataclass_fields__), "baseline tooth")
        if row["kind"] not in ("molar", "premolar", "anterior"):
            raise ValueError("invalid tooth type")
        if row["walls"] not in ("one", "two", "three", "combined"):
            raise ValueError("invalid wall category")
        depth = real(row["depth"], "baseline depth")
        if depth < 0:
            raise ValueError("negative baseline depth")
        return cls(
            string(row["key"], "tooth"),
            row["kind"],
            row["walls"],
            boolean(row["furcation"], "furcation"),
            boolean(row["perforation"], "perforation"),
            boolean(row["restored"], "restored"),
            depth,
        )


@dataclass(frozen=True)
class Screening:
    patient: str
    site: str
    stage: int
    intrabony: bool
    days_to_reference: int
    analyzable: bool
    edentulous: bool
    prior_regeneration: bool
    complete: bool
    age: float | None
    female: bool | None
    smoking: bool | None
    diabetes: bool | None
    teeth: tuple[BaselineTooth, ...]

    def disposition(self) -> str:
        if self.stage not in (3, 4) or not self.intrabony or self.days_to_reference > 90:
            return "outside_entry_criteria"
        if not self.analyzable:
            return "unanalyzable"
        if self.edentulous:
            return "edentulous_index"
        if self.prior_regeneration:
            return "previous_regeneration"
        if not self.complete:
            return "incomplete_record"
        return "included"

    @classmethod
    def read(cls, value: object) -> Screening:
        data = obj(value, "screening")
        keys(data, set(cls.__dataclass_fields__), "screening")
        if data["site"] not in ("A", "B", "C", "D"):
            raise ValueError("unexpected screening site")
        for key in ("intrabony", "analyzable", "edentulous", "prior_regeneration", "complete"):
            boolean(data[key], key)
        for key in ("female", "smoking", "diabetes"):
            if data[key] is not None:
                boolean(data[key], key)
        age = data["age"]
        if age is not None and real(age, "age") < 0:
            raise ValueError("negative age")
        integer(data["days_to_reference"], "reference interval")
        integer(data["stage"], "stage", 1)
        string(data["patient"], "patient")
        if not isinstance(data["teeth"], list):
            raise ValueError("teeth must be a list")
        data["teeth"] = tuple(BaselineTooth.read(t) for t in data["teeth"])
        item = cls(**data)
        if item.disposition() == "included":
            sequence(list(item.teeth), "included teeth")
        if len({r.key for r in item.teeth}) != len(item.teeth):
            raise ValueError("repeated baseline tooth")
        return item


def describe_baseline(rows: list[Screening]) -> dict[str, Any]:
    teeth = [tooth for row in rows for tooth in row.teeth]
    result: dict[str, Any] = {"patients": len(rows), "teeth": len(teeth)}
    for field in ("kind", "walls"):
        result[field] = dict(Counter(getattr(tooth, field) for tooth in teeth))
    for field in ("furcation", "perforation", "restored"):
        count = sum(getattr(t, field) for t in teeth)
        result[field] = Proportion(count, len(teeth)).summary()
    result["depth_mm"] = mean(t.depth for t in teeth) if teeth else None
    for field in ("female", "smoking", "diabetes"):
        observed = [getattr(r, field) for r in rows if getattr(r, field) is not None]
        result[field] = Proportion(sum(observed), len(observed)).summary()
    ages = [r.age for r in rows if r.age is not None]
    result["age"] = {
        "n": len(ages),
        "mean": mean(ages) if ages else None,
        "sd": stdev(ages) if len(ages) > 1 else None,
    }
    return result


def eligibility_report(path: Path) -> dict[str, Any]:
    flow: Counter[str] = Counter()
    by_site: dict[str, list[Screening]] = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = Screening.read(json.loads(line))
            if row.patient in seen:
                raise ValueError("duplicate screened patient")
            seen.add(row.patient)
            status = row.disposition()
            flow[status] += 1
            if status == "included":
                by_site[row.site].append(row)
    if not seen:
        raise ValueError("empty screening cohort")
    return {
        "screened": len(seen),
        "disposition": dict(flow),
        "overall": describe_baseline([r for site in by_site.values() for r in site]),
        "sites": {name: describe_baseline(site) for name, site in sorted(by_site.items())},
    }
