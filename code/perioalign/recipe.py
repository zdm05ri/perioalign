from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from .values import integer, keys, obj, real


@dataclass(frozen=True)
class Recipe:
    image_size: int
    patch: int
    width: int
    blocks: int
    heads: int
    expansion: int
    rank: int
    alpha: float
    vocabulary: int
    note_limit: int
    decoder_width: int
    budget: int
    batch: int
    epochs: int
    lr: float
    decay: float
    grad_clip: float
    temperature: float
    ordinal_weight: float
    text_weight: float
    contradiction_weight: float
    seed: int
    variant: str

    @classmethod
    def load(cls, path: Path, overrides: dict[str, Any] | None = None) -> Recipe:
        with path.open(encoding="utf-8") as stream:
            raw = obj(yaml.safe_load(stream), "recipe")
        if overrides:
            raw.update(overrides)
        keys(raw, {f.name for f in fields(cls)}, "recipe")
        parsed = cls(**raw)
        parsed.validate()
        return parsed

    def changed(self, **values: Any) -> Recipe:
        result = replace(self, **values)
        result.validate()
        return result

    def validate(self) -> None:
        for field in (
            "image_size",
            "patch",
            "width",
            "blocks",
            "heads",
            "expansion",
            "rank",
            "vocabulary",
            "note_limit",
            "decoder_width",
            "budget",
            "batch",
            "epochs",
        ):
            integer(getattr(self, field), field, 1)
        integer(self.seed, "seed")
        if self.image_size % self.patch or self.width % self.heads:
            raise ValueError("patch and attention dimensions must divide evenly")
        if self.blocks < 4 or self.note_limit < 2 or self.vocabulary < 3:
            raise ValueError("architecture too small for adaptation or text")
        for name in ("alpha", "lr", "grad_clip", "temperature"):
            if real(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("decay", "ordinal_weight", "text_weight", "contradiction_weight"):
            if real(getattr(self, name), name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.variant not in (
            "full",
            "dense",
            "no_description",
            "no_ordinal",
            "no_lora",
            "no_alignment",
            "general_text",
        ):
            raise ValueError("unrecognised ablation")
