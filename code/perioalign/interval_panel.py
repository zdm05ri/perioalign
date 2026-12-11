from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from typing import Any

import numpy as np

from .calibration import DepthInterval, Temperature, interval_audit, reliability
from .reference_panel import Observation


def logits(rows: list[Observation]) -> list[float]:
    p = np.clip([r.probability for r in rows], 1e-8, 1 - 1e-8)
    return list(map(float, np.log(p) - np.log1p(-p)))


def evaluate_calibration(rows: list[Observation], nominal: float, bins: int) -> dict[str, Any]:
    calibration = [r for r in rows if r.window == "calibration" and r.ref is not None]
    if not calibration:
        raise ValueError("a reference-bearing calibration fold is required")
    held = [r for r in rows if r.window != "calibration"]
    if set(r.patient for r in calibration).intersection(r.patient for r in held):
        raise ValueError("calibration and evaluation patients overlap")
    conformal = DepthInterval.calibrate(
        [r.ref.depth for r in calibration if r.ref is not None],
        [r.estimate.depth for r in calibration],
        [r.scale for r in calibration],
        nominal,
    )
    temp = Temperature.fit(
        logits(calibration), [r.ref.furcation for r in calibration if r.ref is not None]
    )
    groups: dict[str, list[Observation]] = defaultdict(list)
    for row in held:
        groups[row.window].append(row)
    result: dict[str, Any] = {
        "calibration_teeth": len(calibration),
        "radius": conformal.radius,
        "nominal": nominal,
        "inverse_temperature": temp.inverse,
        "tiers": {},
    }
    for name, panel in groups.items():
        mask = np.array([r.ref is not None for r in panel])
        pred = np.array([r.estimate.depth for r in panel])
        lower, upper = conformal.bounds(pred, [r.scale for r in panel])
        audited: dict[str, Any] = {
            "mapped": len(panel),
            "with_reference": int(mask.sum()),
            "all_abstentions": int(((upper - lower) > 3).sum()),
        }
        if mask.any():
            observed = [r.ref for r in panel if r.ref is not None]
            audited["depth"] = interval_audit(
                [r.depth for r in observed], pred[mask], lower[mask], upper[mask]
            )
            calibrated = temp.transform(logits(panel))
            scores = reliability([r.furcation for r in observed], calibrated[mask], bins)
            audited["furcation"] = {
                "ece": scores.ece,
                "brier": scores.brier,
                "reliability": [asdict(b) for b in scores.bins],
            }
        result["tiers"][name] = audited
    return result
