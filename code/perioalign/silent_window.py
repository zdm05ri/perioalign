from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .eligibility import boolean
from .metric_core import Confusion, Proportion
from .values import integer, keys, obj, real, string


@dataclass(frozen=True)
class SurgicalRecord:
    day: int
    indicated: bool
    walls: str
    depth: float
    reason: str | None
    attribution: str | None

    @classmethod
    def read(cls, value: object) -> SurgicalRecord:
        row = obj(value, "surgery")
        keys(row, set(cls.__dataclass_fields__), "surgery")
        day = integer(row["day"], "days since scoring")
        indicated = boolean(row["indicated"], "reference indication")
        depth = real(row["depth"], "surgical depth")
        if depth < 0 or row["walls"] not in ("one", "two", "three", "combined"):
            raise ValueError("invalid surgery reference")
        if row["reason"] not in (None, "no_defect", "furcation", "fracture", "endodontic", "other"):
            raise ValueError("unknown false flag reason")
        if row["attribution"] not in (None, "map", "note", "neither"):
            raise ValueError("unknown adjudication")
        return cls(day, indicated, row["walls"], depth, row["reason"], row["attribution"])


@dataclass(frozen=True)
class ScoredTooth:
    key: str
    map_plan: str
    note_plan: str
    indicated: bool
    width: float
    estimate: float | None
    surgery: SurgicalRecord | None

    @classmethod
    def read(cls, value: object) -> ScoredTooth:
        row = obj(value, "scored tooth")
        keys(row, set(cls.__dataclass_fields__), "scored tooth")
        width = real(row["width"], "depth interval width")
        if width < 0:
            raise ValueError("negative interval width")
        estimate = row["estimate"]
        if estimate is not None and real(estimate, "depth estimate") < 0:
            raise ValueError("negative depth estimate")
        if (width > 3) != (estimate is None):
            raise ValueError("released depth conflicts with interval width")
        surgery = None if row["surgery"] is None else SurgicalRecord.read(row["surgery"])
        return cls(
            string(row["key"], "tooth key"),
            string(row["map_plan"], "map plan"),
            string(row["note_plan"], "note plan"),
            boolean(row["indicated"], "map indication"),
            width,
            estimate,
            surgery,
        )

    @property
    def discordant(self) -> bool:
        return self.map_plan != self.note_plan


@dataclass(frozen=True)
class Encounter:
    case: str
    site: str
    month: int
    eligible: bool
    scored: bool
    latency: float | None
    route: str | None
    teeth: tuple[ScoredTooth, ...]

    @classmethod
    def read(cls, value: object) -> Encounter:
        row = obj(value, "encounter")
        keys(row, set(cls.__dataclass_fields__), "encounter")
        case = string(row["case"], "case")
        site = string(row["site"], "site")
        month = integer(row["month"], "month", 1)
        if site not in ("A", "B", "D") or month > 6:
            raise ValueError("case outside silent window")
        eligible = boolean(row["eligible"], "eligible")
        scored = boolean(row["scored"], "scored")
        if scored and not eligible:
            raise ValueError("ineligible case scored")
        if not isinstance(row["teeth"], list):
            raise ValueError("case teeth must be a list")
        teeth = tuple(ScoredTooth.read(t) for t in row["teeth"])
        if len({t.key for t in teeth}) != len(teeth):
            raise ValueError("duplicate scored tooth")
        if bool(teeth) != scored:
            raise ValueError("teeth and scoring status disagree")
        route = row["route"]
        if route not in (None, "chart", "worklist", "other"):
            raise ValueError("unknown discordance route")
        if any(t.discordant for t in teeth) != (route is not None):
            raise ValueError("discordance and route disagree")
        latency = row["latency"]
        if (latency is None) == scored:
            raise ValueError("latency and scoring status disagree")
        if latency is not None and real(latency, "latency") < 0:
            raise ValueError("negative latency")
        return cls(case, site, month, eligible, scored, latency, route, teeth)


def latency_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    q1, median, q3, q95 = np.quantile(values, [0.25, 0.5, 0.75, 0.95])
    return {"q1_s": float(q1), "median_s": float(median), "q3_s": float(q3), "p95_s": float(q95)}


def silent_summary(rows: list[Encounter]) -> dict[str, Any]:
    eligible = sum(r.eligible for r in rows)
    scored = sum(r.scored for r in rows)
    teeth = [t for r in rows for t in r.teeth]
    valid = [(t, t.surgery) for t in teeth if t.surgery is not None and t.surgery.day <= 90]
    errors = [abs(t.estimate - s.depth) for t, s in valid if t.estimate is not None]
    discordances = sum(r.route is not None for r in rows)
    result: dict[str, Any] = {
        "accrued": len(rows),
        "eligible": eligible,
        "scored": scored,
        "coverage_eligible": Proportion(scored, eligible).summary(),
        "coverage_accrued": Proportion(scored, len(rows)).summary(),
        "mapped": len(teeth),
        "in_window_reference": len(valid),
        "mapped_without_reference": len(teeth) - len(valid),
        "case_discordance": Proportion(discordances, scored).summary(),
        "tooth_discordance": Proportion(sum(t.discordant for t in teeth), len(teeth)).summary(),
        "abstention": Proportion(sum(t.width > 3 for t in teeth), len(teeth)).summary(),
        "routes": dict(Counter(r.route for r in rows if r.route is not None)),
        "latency": latency_summary([r.latency for r in rows if r.latency is not None]),
        "reference_depth_mae_mm": float(np.mean(errors)) if errors else None,
        "reference_depth_returned": len(errors),
    }
    if valid:
        matrix = Confusion.count([s.indicated for _, s in valid], [t.indicated for t, _ in valid])
        false_flags = [s for t, s in valid if t.indicated and not s.indicated]
        misses = [s for t, s in valid if s.indicated and not t.indicated]
        high_risk = sum(s.depth >= 3 and s.walls == "three" for s in misses)
        result.update(
            {
                "classification": {k: v.summary() for k, v in matrix.rates().items()},
                "high_risk_missed": Proportion(high_risk, matrix.tp + matrix.fn).summary(),
                "false_flag_causes": dict(Counter(s.reason or "unclassified" for s in false_flags)),
                "tooth_adjudication": dict(
                    Counter(s.attribution or "unrecorded" for t, s in valid if t.discordant)
                ),
            }
        )
    return result


def silent_report(path: Path) -> dict[str, Any]:
    rows = []
    keys_seen = set()
    sites: dict[str, list[Encounter]] = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            case = Encounter.read(json.loads(line))
            if case.case in keys_seen:
                raise ValueError("repeated silent encounter")
            keys_seen.add(case.case)
            rows.append(case)
            sites[case.site].append(case)
    if not rows:
        raise ValueError("empty silent window")
    return {
        "overall": silent_summary(rows),
        "by_site": {k: silent_summary(v) for k, v in sites.items()},
    }
