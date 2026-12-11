from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def obj(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def keys(value: Mapping[str, object], expected: set[str], name: str) -> None:
    difference = expected.symmetric_difference(value)
    if difference:
        raise ValueError(f"{name} has missing or extra fields: {sorted(difference)}")


def string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} requires text")
    return value


def integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} requires an integer >= {minimum}")
    return value


def real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} requires a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} requires a nonempty list")
    return list(value)


def local_path(base: Path, value: object) -> Path:
    name = Path(string(value, "relative file"))
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("resource must be relative to its manifest")
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("resource points outside its manifest directory")
    return path


def read_object(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        return obj(json.load(source), "document")


def unique(values: list[str], name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {name}")
