from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .eligibility import boolean
from .metric_core import Confusion, Proportion
from .values import keys, obj, real, string


@dataclass(frozen=True)
class ExtensionCase:
    case: str
    site: str
    change: str
    confirmed: str | None
    hours: float
    operative: bool
    reference: bool | None

    @classmethod
    def read(cls, value: object) -> ExtensionCase:
        row = obj(value, "extension case")
        keys(row, set(cls.__dataclass_fields__), "extension case")
        site = string(row["site"], "site")
        if site not in ("A", "B"):
            raise ValueError("unknown extension site")
        change = string(row["change"], "change")
        if change not in ("unchanged", "escalated", "de_escalated", "configuration"):
            raise ValueError("unknown change type")
        confirmation = row["confirmed"]
        if confirmation not in (None, "yes", "no", "indeterminate"):
            raise ValueError("invalid adjudication")
        if confirmation is not None and change == "unchanged":
            raise ValueError("only changes receive a change adjudication")
        hours = real(row["hours"], "decision time")
        if hours < 0:
            raise ValueError("negative decision time")
        reference = row["reference"]
        if reference is not None:
            boolean(reference, "reference")
        return cls(
            string(row["case"], "case"),
            site,
            change,
            confirmation,
            hours,
            boolean(row["operative"], "operative"),
            reference,
        )


def extension_summary(cases: list[ExtensionCase]) -> dict[str, Any]:
    if not cases or len(set(r.case for r in cases)) != len(cases):
        raise ValueError("empty extension or repeated encounter")
    changes = [r for r in cases if r.change != "unchanged"]
    adjudicated = [r for r in changes if r.confirmed is not None]
    changed = Proportion(len(changes), len(cases))
    confirmed = Proportion(sum(r.confirmed == "yes" for r in adjudicated), len(adjudicated))
    observed = [(r.operative, r.reference) for r in cases if r.reference is not None]
    benefit = None
    if observed:
        confusion = Confusion.count([ref for _, ref in observed], [op for op, _ in observed])
        benefit = confusion.benefit(0.20)
    return {
        "cases": len(cases),
        "change_rate": changed.summary(),
        "confirmation_rate": confirmed.summary(),
        "changes": dict(Counter(r.change for r in changes)),
        "unadjudicated_changes": len(changes) - len(adjudicated),
        "adjudication": dict(Counter(r.confirmed for r in adjudicated)),
        "decision_hours_median": median(r.hours for r in cases),
        "benefit_reference_cases": len(observed),
        "net_benefit": benefit,
        "decision_criterion": (
            (
                len(changes) * 10 > len(cases)
                and confirmed.numerator * 3 >= 2 * confirmed.denominator
            )
            if confirmed.denominator
            else None
        ),
    }


def extension_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return extension_summary([ExtensionCase.read(json.loads(line)) for line in stream])
