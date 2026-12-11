from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .accrual import Tooth, partition, read_manifest
from .phenotype import MEASUREMENTS, TRAITS, Ontology
from .projections import ProjectionSet
from .recipe import Recipe
from .state import digest


@dataclass(frozen=True)
class Ownership:
    site: str
    patient: str
    partition: str


@dataclass(frozen=True)
class Discrepancy:
    category: str
    occurrences: int


class ImageInventory:
    def __init__(self) -> None:
        self.content: dict[str, set[Ownership]] = defaultdict(set)
        self.files: dict[Path, str] = {}
        self.paths_per_digest: dict[str, int] = defaultdict(int)
        self.uses = 0

    def add(self, path: Path, owner: Ownership) -> None:
        identifier = self.files.get(path)
        if identifier is None:
            identifier = digest(path)
            self.files[path] = identifier
            self.paths_per_digest[identifier] += 1
        self.content[identifier].add(owner)
        self.uses += 1

    def discrepancies(self) -> list[Discrepancy]:
        categories: Counter[str] = Counter()
        for uses in self.content.values():
            if len({owner.patient for owner in uses}) > 1:
                categories["identical_radiograph_multiple_patients"] += 1
            if len({owner.partition for owner in uses}) > 1:
                categories["identical_radiograph_multiple_partitions"] += 1
            if len({owner.site for owner in uses}) > 1:
                categories["identical_radiograph_multiple_sites"] += 1
        return [Discrepancy(k, v) for k, v in sorted(categories.items())]

    def summary(self) -> dict[str, Any]:
        return {
            "references": self.uses,
            "distinct_files": len(self.files),
            "distinct_contents": len(self.content),
            "contents_at_multiple_paths": sum(n > 1 for n in self.paths_per_digest.values()),
            "contents_with_single_owner": sum(len(owners) == 1 for owners in self.content.values()),
        }


class AttributeCoverage:
    def __init__(self, bank: Ontology) -> None:
        self.bank = bank
        self.teeth = 0
        self.missing: Counter[str] = Counter()
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.outside_centers: Counter[str] = Counter()
        self.note_only = 0
        self.no_supervision = 0
        self.with_embedding = 0
        self.with_tokens = 0

    def observe(self, row: Tooth) -> None:
        self.teeth += 1
        any_attribute = False
        for trait in self.bank.traits:
            value = row.target_attributes.get(trait.name)
            if value is None:
                self.missing[trait.name] += 1
                continue
            any_attribute = True
            if trait.name in MEASUREMENTS:
                number = float(value)
                if number < trait.centers[0] or number > trait.centers[-1]:
                    self.outside_centers[trait.name] += 1
            else:
                self.counts[trait.name][str(value)] += 1
        has_text = row.note_embedding is not None or bool(row.note_tokens)
        self.with_embedding += int(row.note_embedding is not None)
        self.with_tokens += int(bool(row.note_tokens))
        self.note_only += int(has_text and not any_attribute)
        self.no_supervision += int(not has_text and not any_attribute)

    def finalize(self) -> dict[str, Any]:
        categorical = {}
        for trait in self.bank.traits:
            if trait.name not in MEASUREMENTS:
                categorical[trait.name] = {
                    label: self.counts[trait.name][label] for label in trait.labels
                }
        return {
            "teeth": self.teeth,
            "present": {k: self.teeth - self.missing[k] for k in TRAITS},
            "categorical_support": categorical,
            "outside_interpolation_centers": {k: self.outside_centers[k] for k in MEASUREMENTS},
            "has_note_embedding": self.with_embedding,
            "has_teacher_tokens": self.with_tokens,
            "only_text_supervision": self.note_only,
            "no_supervision": self.no_supervision,
        }


def audit_cohort(cfg: Recipe, manifest: Path, ontology: Path) -> dict[str, Any]:
    bank = Ontology.load(ontology)
    selected = partition(read_manifest(manifest), cfg.budget)
    partitions = {
        "adaptation": selected.adaptation,
        "held_out": selected.held_out,
        "excluded_siblings": selected.excluded_siblings,
        "outside_cbct_subset": selected.outside_cbct_subset,
    }
    for window in ("later", "silent", "extension"):
        partitions[window] = tuple(r for r in selected.transport if r.window == window)
    images = ImageInventory()
    groups = {}
    errors: Counter[str] = Counter()
    signature = hashlib.sha256()
    for name, rows in partitions.items():
        by_site: dict[str, AttributeCoverage] = {}
        source = ProjectionSet(rows, bank, cfg.image_size, cfg.vocabulary, cfg.note_limit)
        support = []
        for i, row in enumerate(rows):
            sample = source[i]
            owner = Ownership(row.site, row.patient, name)
            for view in row.views:
                images.add(view.radiograph, owner)
            if row.site not in by_site:
                by_site[row.site] = AttributeCoverage(bank)
            by_site[row.site].observe(row)
            percentages = sample.regions.flatten(1).mean(1)
            support.extend(percentages.tolist())
            signature.update(sample.target.numpy().tobytes())
            if (
                name == "adaptation"
                and not sample.target.any()
                and not row.note_tokens
                and not sample.paired
            ):
                errors["adaptation_tooth_without_supervision"] += 1
        values = torch.tensor(support) if support else None
        groups[name] = {
            "sites": {k: c.finalize() for k, c in sorted(by_site.items())},
            "views": len(support),
            "minimum_region_fraction": float(values.min()) if values is not None else None,
            "mean_region_fraction": float(values.mean()) if values is not None else None,
        }
    discrepancies = images.discrepancies()
    discrepancies.extend(Discrepancy(k, v) for k, v in sorted(errors.items()))
    return {
        "manifest_sha256": digest(manifest),
        "target_sequence_sha256": signature.hexdigest(),
        "partitions": groups,
        "radiographs": images.summary(),
        "issues": [asdict(issue) for issue in discrepancies],
    }
