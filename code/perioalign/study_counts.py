from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .accrual import SITES, Tooth, partition, read_manifest
from .eligibility import eligibility_report
from .film_bank import film_index
from .silent_window import silent_report


def dimensions(rows: Sequence[Tooth]) -> dict[str, int]:
    return {
        "patients": len({r.patient for r in rows}),
        "studies": len({(r.site, r.study) for r in rows}),
        "teeth": len(rows),
        "volumes": len({(r.site, r.volume) for r in rows if r.volume is not None}),
    }


def study_counts(
    manifest: Path,
    films: Path | None = None,
    screening: Path | None = None,
    encounters: Path | None = None,
) -> dict[str, Any]:
    rows = read_manifest(manifest)
    if any(r.study is None for r in rows):
        raise ValueError("manuscript comparison requires explicit study and reference fields")
    sections: dict[str, Any] = {}

    def compare(
        name: str, source: str, expected: dict[str, int], observed: dict[str, int] | None
    ) -> None:
        measured = None if observed is None else {k: observed[k] for k in expected}
        sections[name] = {
            "source": source,
            "reported": expected,
            "observed": measured,
        }

    mapping = [r for r in rows if r.window == "mapping"]
    compare("retrospective", "Table 1", {"patients": 4806, "teeth": 12476}, dimensions(mapping))
    for site, patients, teeth in zip(
        SITES, (1842, 1396, 1058, 510), (4781, 3628, 2749, 1318), strict=True
    ):
        compare(
            "site_" + site,
            "Table 1",
            {"patients": patients, "teeth": teeth},
            dimensions([r for r in mapping if r.site == site]),
        )
    cbct = [r for r in mapping if r.usable_reference]
    compare(
        "contemporaneous_cbct",
        "§2.1",
        {"patients": 612, "volumes": 612, "teeth": 1489},
        dimensions(cbct),
    )
    split = None
    split_issue = None
    try:
        split = partition(rows, 8)
    except ValueError as exc:
        split_issue = str(exc)
    compare(
        "adaptation",
        "§2.1; §4.3",
        {"volumes": 32, "teeth": 79},
        dimensions(split.adaptation) if split is not None else None,
    )
    compare(
        "held_out",
        "Table 2",
        {"volumes": 580, "teeth": 1410},
        dimensions(split.held_out) if split is not None else None,
    )
    compare(
        "later",
        "Table 3; §2.3",
        {"patients": 214, "teeth": 502},
        dimensions([r for r in rows if r.window == "later"]),
    )
    silent = [r for r in rows if r.window == "silent"]
    compare("silent_scored", "§4.7", {"studies": 1381, "teeth": 3102}, dimensions(silent))
    compare(
        "silent_surgery",
        "§2.4; §4.7",
        {"patients": 186, "teeth": 402},
        dimensions([r for r in silent if r.usable_reference]),
    )
    compare(
        "extension",
        "§4.7",
        {"patients": 141, "teeth": 338},
        dimensions([r for r in rows if r.window == "extension"]),
    )
    flow = eligibility_report(screening) if screening is not None else None
    compare(
        "screening",
        "§4.1",
        {"screened": 5214},
        {"screened": flow["screened"]} if flow is not None else None,
    )
    log = silent_report(encounters)["overall"] if encounters is not None else None
    compare("silent_accrual", "Table 6", {"accrued": 2318, "eligible": 1404, "scored": 1381}, log)
    index = film_index(films, set()) if films is not None else None
    compare(
        "unlabelled",
        "§4.3",
        {"images": 41208, "sites": 4},
        (
            {"images": len(index), "sites": len({f.site for f in index})}
            if index is not None
            else None
        ),
    )
    return {
        "comparison": "Counts in this export against the complete manuscript cohort",
        "parts": sections,
        "adaptation_partition_issue": split_issue,
    }
