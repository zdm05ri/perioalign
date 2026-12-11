from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .values import integer, keys, local_path, obj, sequence, string

WINDOWS = ("mapping", "later", "silent", "extension")
SITES = ("A", "B", "C", "D")


WALL_CLASSES = ("one", "two", "three")


def wall_target(anatomy: object, adjudicated: object) -> str | None:
    if adjudicated is not None:
        if adjudicated not in WALL_CLASSES or anatomy not in (None, "combined", adjudicated):
            raise ValueError("adjudicated wall class conflicts with the anatomical label")
        return str(adjudicated)
    if anatomy is None or anatomy == "combined":
        return None
    if anatomy not in WALL_CLASSES:
        raise ValueError("unknown anatomical wall class")
    return str(anatomy)


def reference_eligible(window: str, source: str | None, days: int | None) -> bool:
    if days is None or source is None:
        return False
    if source not in ("cbct", "surgery") or days < 0:
        raise ValueError("invalid reference source or interval")
    if window in ("mapping", "held_out"):
        return source == "cbct" and days <= 30
    if window == "later":
        return days <= 90
    if window == "silent":
        return source == "surgery" and days <= 90
    if window == "extension":
        return source == "surgery"
    raise ValueError("unknown reference window")


@dataclass(frozen=True)
class View:
    radiograph: Path
    region: Path
    modality: str | None = None


@dataclass(frozen=True)
class Tooth:
    site: str
    patient: str
    tooth: str
    volume: str | None
    order: int | None
    window: str
    views: tuple[View, ...]
    attributes: dict[str, Any]
    note_tokens: tuple[int, ...]
    note_embedding: Path | None

    study: str | None = None
    reference_source: str | None = None
    reference_days: int | None = None
    adjudicated_walls: str | None = None

    @property
    def usable_reference(self) -> bool:
        return self.study is None or reference_eligible(
            self.window, self.reference_source, self.reference_days
        )

    @property
    def target_attributes(self) -> dict[str, Any]:
        if self.study is None:
            return self.attributes
        if not self.usable_reference:
            return {}
        return {
            **self.attributes,
            "walls": wall_target(self.attributes.get("walls"), self.adjudicated_walls),
        }

    @classmethod
    def read(cls, value: object, root: Path) -> Tooth:
        row = obj(value, "tooth")
        linked = "study" in row or "reference" in row
        identifiers_required = {"study", "reference"} if linked else {"volume", "order"}
        keys(
            row,
            {
                "site",
                "patient",
                "tooth",
                "window",
                "views",
                "attributes",
                "note_tokens",
                "note_embedding",
            }
            | identifiers_required,
            "tooth",
        )
        site = string(row["site"], "site")
        window = string(row["window"], "window")
        if site not in SITES or window not in WINDOWS:
            raise ValueError("unknown site or window")
        allowed = {"later": {"B", "C"}, "silent": {"A", "B", "D"}, "extension": {"A", "B"}}
        if window in allowed and site not in allowed[window]:
            raise ValueError("site did not participate in this window")
        attributes = obj(row["attributes"], "attributes")
        adjudicated = None
        study = string(row["study"], "study") if linked else None
        source = None
        days = None
        volume = None
        order = None
        if not linked:
            volume = string(row["volume"], "volume")
            order = integer(row["order"], "order")
        elif row["reference"] is not None:
            reference = obj(row["reference"], "linked reference")
            source = string(reference.get("source"), "reference source")
            if source not in ("cbct", "surgery"):
                raise ValueError("unknown reference source")
            fields = {"source", "days"}
            if "wall_class" in reference:
                fields.add("wall_class")
                adjudicated = wall_target(attributes.get("walls"), reference["wall_class"])
            if source == "cbct":
                fields.add("volume")
                volume = string(reference.get("volume"), "volume")
                if window == "mapping":
                    fields.add("order")
                    order = integer(reference.get("order"), "volume accrual order")
            keys(reference, fields, "linked reference")
            days = integer(reference["days"], "days to reference")
        views = []
        for item in sequence(row["views"], "views"):
            view = obj(item, "view")
            keys(
                view,
                {"radiograph", "region", "modality"} if linked else {"radiograph", "region"},
                "view",
            )
            modality = view.get("modality")
            if linked and modality not in ("periapical", "panoramic"):
                raise ValueError("only periapical and panoramic projections are image inputs")
            views.append(
                View(
                    local_path(root, view["radiograph"]), local_path(root, view["region"]), modality
                )
            )
        if len({v.radiograph for v in views}) != len(views):
            raise ValueError("repeated radiograph for the same tooth")
        tokens = row["note_tokens"]
        if not isinstance(tokens, list):
            raise ValueError("note_tokens must be a list")
        identifiers = tuple(integer(t, "note token", 1) for t in tokens)
        if len(identifiers) == 1:
            raise ValueError("encoded note requires start and end tokens")
        embedding = row["note_embedding"]
        return cls(
            site,
            string(row["patient"], "patient"),
            string(row["tooth"], "tooth"),
            volume,
            order,
            window,
            tuple(views),
            attributes,
            identifiers,
            local_path(root, embedding) if embedding is not None else None,
            study,
            source,
            days,
            adjudicated,
        )


def read_manifest(path: Path) -> list[Tooth]:
    result: list[Tooth] = []
    observed: set[tuple[str, str, str, str]] = set()
    studies: dict[tuple[str, str], tuple[str, str]] = {}
    patients: dict[str, tuple[str, str]] = {}
    volumes: dict[tuple[str, str], tuple[str, int | None]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = Tooth.read(json.loads(line), path.parent)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"invalid tooth record at line {line_number}: {exc}") from exc
            if result and (result[0].study is None) != (record.study is None):
                raise ValueError("use one reference schema per manifest")
            encounter = record.study or record.volume
            if encounter is None:
                raise ValueError("missing study key")
            site_namespace = record.site if record.study is not None else ""
            owner = record.patient, record.window
            if studies.setdefault((site_namespace, encounter), owner) != owner:
                raise ValueError("inconsistent study ownership")
            key = (record.site, record.patient, encounter, record.tooth)
            if key in observed:
                raise ValueError("duplicated tooth in a study")
            observed.add(key)
            period = (
                "prospective"
                if record.study is not None and record.window in ("silent", "extension")
                else record.window
            )
            scope = (record.site, period)
            if patients.setdefault(record.patient, scope) != scope:
                raise ValueError("patient crosses site or study window")
            volume_key = (record.patient, record.order)
            if (
                record.volume is not None
                and volumes.setdefault((site_namespace, record.volume), volume_key) != volume_key
            ):
                raise ValueError("inconsistent volume ownership or accrual order")
            result.append(record)
    if not result:
        raise ValueError("empty tooth manifest")
    return result


@dataclass(frozen=True)
class Partition:
    adaptation: tuple[Tooth, ...]
    held_out: tuple[Tooth, ...]
    excluded_siblings: tuple[Tooth, ...]
    transport: tuple[Tooth, ...]
    outside_cbct_subset: tuple[Tooth, ...]

    def counts(self) -> dict[str, dict[str, int]]:
        parts = {
            "adaptation": self.adaptation,
            "held_out": self.held_out,
            "excluded_siblings": self.excluded_siblings,
            "transport": self.transport,
            "outside_cbct_subset": self.outside_cbct_subset,
        }
        return {
            name: {
                "teeth": len(rows),
                "patients": len({r.patient for r in rows}),
                "volumes": len({(r.site, r.volume) for r in rows if r.volume is not None}),
            }
            for name, rows in parts.items()
        }


def partition(records: Iterable[Tooth], budget: int) -> Partition:
    if budget <= 0:
        raise ValueError("budget must be positive")
    rows = tuple(records)
    mapping = tuple(r for r in rows if r.window == "mapping")
    candidates = tuple(r for r in mapping if r.usable_reference)
    site_orders: dict[str, dict[int, str]] = {r.site: {} for r in mapping}
    for row in candidates:
        if row.study is not None and not any(
            value is not None for value in row.target_attributes.values()
        ):
            continue
        if row.volume is None or row.order is None:
            raise ValueError("CBCT subset requires a volume and accrual order")
        previous = site_orders[row.site].setdefault(row.order, row.volume)
        if previous != row.volume:
            raise ValueError("ambiguous volume accrual order within site")
    if not site_orders:
        raise ValueError("no mapping data")
    selected: set[tuple[str, str]] = set()
    for site, order in site_orders.items():
        if len(order) < budget:
            raise ValueError("insufficient volumes to meet the per-site budget")
        selected.update((site, order[k]) for k in sorted(order)[:budget])
    adaptation = tuple(r for r in candidates if (r.site, r.volume) in selected)
    patients = {r.patient for r in adaptation}
    remaining = [r for r in candidates if (r.site, r.volume) not in selected]
    transport = tuple(r for r in rows if r.window != "mapping")
    if patients.intersection(r.patient for r in transport):
        raise ValueError("transport patient in adaptation")
    return Partition(
        adaptation,
        tuple(r for r in remaining if r.patient not in patients),
        tuple(r for r in remaining if r.patient in patients),
        transport,
        tuple(r for r in mapping if not r.usable_reference),
    )
