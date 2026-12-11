from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .values import integer, keys, local_path, obj, sequence, string


def label_plane(path: Path) -> NDArray[np.int64]:
    plane = np.load(path, allow_pickle=False)
    if plane.ndim not in (2, 3) or not plane.size or not np.issubdtype(plane.dtype, np.integer):
        raise ValueError("label maps must be nonempty integer planes or volumes")
    result: NDArray[np.int64] = plane.astype(np.int64)
    return result


@dataclass(frozen=True)
class OverlapCounts:
    intersection: int
    reference: int
    predicted: int

    @property
    def dice(self) -> float | None:
        total = self.reference + self.predicted
        return 2 * self.intersection / total if total else None

    def plus(self, other: OverlapCounts) -> OverlapCounts:
        return OverlapCounts(
            self.intersection + other.intersection,
            self.reference + other.reference,
            self.predicted + other.predicted,
        )


@dataclass(frozen=True)
class LabelField:
    name: str
    values: tuple[int, ...]
    ignore: int | None

    @classmethod
    def read(cls, value: object) -> LabelField:
        row = obj(value, "label field")
        keys(row, {"name", "values", "ignore"}, "label field")
        values = tuple(integer(q, "foreground value", 1) for q in sequence(row["values"], "values"))
        if len(set(values)) != len(values):
            raise ValueError("duplicate foreground label")
        ignore = row["ignore"]
        if ignore is not None and (type(ignore) is not int or ignore in (0, *values)):
            raise ValueError("invalid unscored reference label")
        return cls(string(row["name"], "attribute"), values, ignore)


def overlap_counts(
    reference: NDArray[np.int64], predicted: NDArray[np.int64], field: LabelField
) -> dict[int, OverlapCounts]:
    if reference.shape != predicted.shape:
        raise ValueError("label maps must share the reference grid")
    observed = (
        reference != field.ignore
        if field.ignore is not None
        else np.ones(reference.shape, dtype=bool)
    )
    ref, est = reference[observed], predicted[observed]
    allowed = (0, *field.values)
    if not np.isin(ref, allowed).all() or not np.isin(est, allowed).all():
        raise ValueError("label outside declared foreground or background classes")
    result = {}
    for value in field.values:
        r, p = ref == value, est == value
        result[value] = OverlapCounts(int((r & p).sum()), int(r.sum()), int(p.sum()))
    return result


def map_overlap(path: Path) -> dict[str, Any]:
    schemas: dict[str, LabelField] = {}
    groups: dict[tuple[str, int], list[OverlapCounts]] = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = obj(json.loads(line), "spatial reference")
            keys(row, {"tooth", "field", "reference", "estimate"}, "spatial reference")
            field = LabelField.read(row["field"])
            if schemas.setdefault(field.name, field) != field:
                raise ValueError("label schema changes across teeth")
            key = (string(row["tooth"], "tooth"), field.name)
            if key in seen:
                raise ValueError("duplicated tooth and attribute map")
            seen.add(key)
            reference = label_plane(local_path(path.parent, row["reference"]))
            estimate = label_plane(local_path(path.parent, row["estimate"]))
            counts = overlap_counts(reference, estimate, field)
            for level, count in counts.items():
                groups[(field.name, level)].append(count)
    if not groups:
        raise ValueError("empty spatial comparison")
    result = []
    for (name, level), group in sorted(groups.items()):
        total = OverlapCounts(0, 0, 0)
        scores = []
        for count in group:
            total = total.plus(count)
            if count.dice is not None:
                scores.append(count.dice)
        result.append(
            {
                "attribute": name,
                "foreground": level,
                "evaluated_maps": len(group),
                "nonempty_maps": len(scores),
                "macro_dice": mean(scores) if scores else None,
                "pooled_dice": total.dice,
                "intersection": total.intersection,
                "predicted_pixels_or_voxels": total.predicted,
                "reference_pixels_or_voxels": total.reference,
            }
        )
    return {"tooth_attribute_maps": len(seen), "labels": result}
