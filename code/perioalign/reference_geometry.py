from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .metric_core import Proportion
from .values import integer, keys, obj, sequence, string

Point = NDArray[np.float64]


@dataclass(frozen=True)
class Frame:
    affine: Point
    shape: tuple[int, int, int]

    @classmethod
    def read(cls, value: object) -> Frame:
        data = obj(value, "volume frame")
        keys(data, {"affine_mm", "shape"}, "volume frame")
        affine = np.asarray(data["affine_mm"], dtype=float)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise ValueError("affine must be a finite homogeneous matrix")
        if not np.allclose(affine[3], [0, 0, 0, 1]):
            raise ValueError("invalid homogeneous coordinate row")
        if np.linalg.matrix_rank(affine[:3, :3]) != 3:
            raise ValueError("singular volume frame")
        shape = sequence(data["shape"], "shape")
        if len(shape) != 3:
            raise ValueError("volume needs three spatial dimensions")
        return cls(
            affine,
            (
                integer(shape[0], "axis", 1),
                integer(shape[1], "axis", 1),
                integer(shape[2], "axis", 1),
            ),
        )

    def position(self, value: object) -> Point:
        index = np.asarray(value, dtype=float)
        if index.shape != (3,) or not np.isfinite(index).all():
            raise ValueError("invalid landmark coordinates")
        if (index < 0).any() or (index > np.array(self.shape) - 1).any():
            raise ValueError("landmark lies outside volume")
        result: Point = self.affine[:3, :3] @ index + self.affine[:3, 3]
        return result


@dataclass(frozen=True)
class Calipers:
    depth_mm: float
    width_mm: float

    @classmethod
    def measure(cls, frame: Frame, data: object) -> Calipers:
        row = obj(data, "calipers")
        keys(row, {"crest", "base", "crestal_pair"}, "calipers")
        crest = frame.position(row["crest"])
        base = frame.position(row["base"])
        pair = sequence(row["crestal_pair"], "crestal pair")
        if len(pair) != 2:
            raise ValueError("width requires two crestal endpoints")
        left, right = (frame.position(p) for p in pair)
        return cls(float(np.linalg.norm(crest - base)), float(np.linalg.norm(right - left)))


@dataclass(frozen=True)
class Consensus:
    first: str
    second: str
    third: str | None
    final: str

    @classmethod
    def resolve(cls, value: object, allowed: set[str]) -> Consensus:
        row = obj(value, "reader assignments")
        keys(row, {"first", "second", "third"}, "reader assignments")
        a, b, c = row["first"], row["second"], row["third"]
        if a not in allowed or b not in allowed or (c is not None and c not in allowed):
            raise ValueError("assignment outside prespecified categories")
        if a != b and c is None:
            raise ValueError("disagreement without adjudication")
        if a == b and c is not None and c != a:
            raise ValueError("adjudication conflicts with concordant assignments")
        return cls(a, b, c, a if a == b else c)


@dataclass(frozen=True)
class ReferenceTooth:
    patient: str
    tooth: str
    site: str
    cbct_lag: int
    calipers: Calipers
    walls: Consensus
    plan: Consensus
    buccal: bool
    lingual: bool

    @classmethod
    def read(cls, row: object) -> ReferenceTooth:
        data = obj(row, "reference tooth")
        keys(
            data,
            {
                "patient",
                "tooth",
                "site",
                "cbct_lag",
                "calipers",
                "frame",
                "walls",
                "plan",
                "buccal",
                "lingual",
            },
            "reference tooth",
        )
        site = string(data["site"], "site")
        if site not in ("A", "B", "C", "D"):
            raise ValueError("unknown reference site")
        frame = Frame.read(data["frame"])
        lag = integer(data["cbct_lag"], "interval in days")
        walls = Consensus.resolve(data["walls"], {"one", "two", "three", "combined"})
        plan = Consensus.resolve(data["plan"], {"lower", "middle", "upper"})
        buccal, lingual = data["buccal"], data["lingual"]
        if type(buccal) is not bool or type(lingual) is not bool:
            raise ValueError("both cortical plates require an observation")
        return cls(
            string(data["patient"], "patient"),
            string(data["tooth"], "tooth"),
            site,
            lag,
            Calipers.measure(frame, data["calipers"]),
            walls,
            plan,
            buccal,
            lingual,
        )


def reference_summary(rows: list[ReferenceTooth]) -> dict[str, Any]:
    eligible = [r for r in rows if r.cbct_lag <= 30]
    walls = Counter(r.walls.final for r in eligible)
    plan = Counter(r.plan.final for r in eligible)
    return {
        "submitted_teeth": len(rows),
        "in_window": len(eligible),
        "outside_30_days": len(rows) - len(eligible),
        "in_window_patients": len({r.patient for r in eligible}),
        "depth_mean_mm": mean(r.calipers.depth_mm for r in eligible) if eligible else None,
        "width_mean_mm": mean(r.calipers.width_mm for r in eligible) if eligible else None,
        "wall_counts": dict(walls),
        "graft_terciles": dict(plan),
        "wall_disagreement": Proportion(
            sum(r.walls.first != r.walls.second for r in eligible), len(eligible)
        ).summary(),
        "plan_disagreement": Proportion(
            sum(r.plan.first != r.plan.second for r in eligible), len(eligible)
        ).summary(),
        "perforation_buccal": sum(r.buccal for r in eligible),
        "perforation_lingual": sum(r.lingual for r in eligible),
        "perforation_either": sum(r.buccal or r.lingual for r in eligible),
    }


def reference_report(path: Path) -> dict[str, Any]:
    sites: dict[str, list[ReferenceTooth]] = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            r = ReferenceTooth.read(json.loads(line))
            key = (r.patient, r.tooth)
            if key in seen:
                raise ValueError("duplicate reference tooth")
            seen.add(key)
            sites[r.site].append(r)
    if not seen:
        raise ValueError("empty reference panel")
    return {
        "overall": reference_summary([r for group in sites.values() for r in group]),
        "sites": {s: reference_summary(group) for s, group in sorted(sites.items())},
    }
