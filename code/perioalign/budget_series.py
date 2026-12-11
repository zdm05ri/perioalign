from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .accrual import Tooth, partition, read_manifest
from .adaptation import fit
from .heldout import evaluate_weights
from .recipe import Recipe


@dataclass(frozen=True)
class BudgetDesign:
    budgets: tuple[int, ...]
    sites: tuple[str, ...]
    common_patients: frozenset[str]
    common_teeth: int
    adaptation_volumes: dict[int, int]

    @classmethod
    def from_records(cls, records: list[Tooth], budgets: tuple[int, ...]) -> BudgetDesign:
        if not budgets or sorted(set(budgets)) != list(budgets) or budgets[0] < 1:
            raise ValueError("annotation budgets must be positive and increase strictly")
        largest = partition(records, budgets[-1])
        common = frozenset(r.patient for r in largest.held_out)
        if not common:
            raise ValueError("largest annotation budget leaves no independent test patients")
        sites = tuple(sorted({r.site for r in largest.adaptation}))
        previous: set[tuple[str, str | None]] = set()
        counts = {}
        for size in budgets:
            design = partition(records, size)
            selected = {(r.site, r.volume) for r in design.adaptation}
            if not previous <= selected:
                raise ValueError("larger annotation budget does not contain the smaller one")
            if common.intersection(r.patient for r in design.adaptation):
                raise ValueError("annotation sweep overlaps common test patients")
            counts[size] = len(selected)
            previous = selected
        return cls(budgets, sites, common, len(largest.held_out), counts)


def fit_series(
    cfg: Recipe,
    manifest: Path,
    ontology: Path,
    base: Path,
    output: Path,
    involved: set[str],
    budgets: tuple[int, ...],
    device: torch.device,
) -> dict[str, Any]:
    design = BudgetDesign.from_records(read_manifest(manifest), budgets)
    output.mkdir(parents=True, exist_ok=True)
    series = []
    for budget in design.budgets:
        state = output / f"volumes_{budget}.pt"
        settings = cfg.changed(budget=budget)
        train = fit(settings, manifest, ontology, base, state, device, resume=state.exists())
        measures = evaluate_weights(
            settings, manifest, ontology, state, device, involved, design.common_patients
        )
        if measures["held_out"]["teeth"] != design.common_teeth:
            raise ValueError("common test support changed within the sweep")
        series.append(
            {
                "volumes_per_site": budget,
                "adaptation_volumes": design.adaptation_volumes[budget],
                "training": asdict(train),
                "held_out": measures["held_out"],
            }
        )
    return {
        "sites": design.sites,
        "common_test_teeth": design.common_teeth,
        "common_test_patients": len(design.common_patients),
        "series": series,
    }
