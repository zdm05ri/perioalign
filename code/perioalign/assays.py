from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .values import integer, keys, obj, real, string


@dataclass(frozen=True)
class Assay:
    experiment: str
    cell: str
    condition: str
    marker: str
    method: str
    replicate: int
    value: float

    @classmethod
    def read(cls, value: object) -> Assay:
        row = obj(value, "assay")
        keys(row, set(cls.__dataclass_fields__), "assay")
        for name in ("experiment", "cell", "condition", "marker", "method"):
            string(row[name], name)
        if row["cell"] not in ("fibroblast", "ligament_stem_cell"):
            raise ValueError("unexpected cell type")
        if row["method"] not in ("transcript", "protein", "mineral_area"):
            raise ValueError("unexpected assay method")
        if real(row["value"], "assay measurement") < 0:
            raise ValueError("negative assay signal")
        integer(row["replicate"], "technical replicate", 1)
        return cls(**row)


def experiment_interval(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("empty experiment set")
    n = len(values)
    center = mean(values)
    interval = None
    if n > 1:
        half = (
            float(import_module("scipy.stats").t.ppf(0.975, n - 1)) * stdev(values) / math.sqrt(n)
        )
        interval = (center - half, center + half)
    return {"experiments": n, "fold_mean": center, "interval95": interval}


def assay_report(path: Path, control: str) -> dict[str, Any]:
    groups: dict[tuple[str, str, str, str, str], dict[int, float]] = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = Assay.read(json.loads(line))
            key = (row.cell, row.method, row.marker, row.experiment, row.condition)
            if row.replicate in groups[key]:
                raise ValueError("technical replicate appears twice")
            groups[key][row.replicate] = row.value
    if not groups:
        raise ValueError("empty assay results")
    means = {key: mean(group.values()) for key, group in groups.items()}
    for cell, method, marker, experiment, condition in list(means):
        if method != "protein" or marker not in ("MMP8", "RANKL"):
            continue
        partner = {"MMP8": "TIMP1", "RANKL": "OPG"}[marker]
        partner_key = (cell, method, partner, experiment, condition)
        if partner_key in means:
            denominator = means[partner_key]
            if denominator <= 0:
                raise ValueError("undefined assay ratio")
            ratio_key = (cell, method, marker + "_over_" + partner, experiment, condition)
            if ratio_key in means:
                raise ValueError("ratio already supplied as a separate analyte")
            means[ratio_key] = means[(cell, method, marker, experiment, condition)] / denominator
    folds: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for (cell, method, marker, experiment, condition), value in means.items():
        if condition == control:
            continue
        paired = (cell, method, marker, experiment, control)
        if paired not in means or means[paired] <= 0:
            raise ValueError("missing or zero within-experiment control")
        folds[(cell, method, marker, condition)].append(value / means[paired])
    return {
        "technical_measurements": sum(len(v) for v in groups.values()),
        "replicates_per_group": sorted({len(v) for v in groups.values()}),
        "summaries": [
            {
                "cell": k[0],
                "method": k[1],
                "marker": k[2],
                "condition": k[3],
                **experiment_interval(values),
            }
            for k, values in sorted(folds.items())
        ],
    }
