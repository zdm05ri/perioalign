from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .values import keys, local_path, obj, read_object, real, sequence, string, unique

TRAITS = ("depth", "width", "walls", "furcation", "perforation", "restoration")
MEASUREMENTS = ("depth", "width")
ORDERED = ("depth", "width", "walls", "furcation")


@dataclass(frozen=True)
class Trait:
    name: str
    labels: tuple[str, ...]
    sentences: tuple[str, ...]
    centers: tuple[float, ...]

    @classmethod
    def read(cls, name: str, data: object) -> Trait:
        entries = sequence(data, name)
        labels = []
        sentences = []
        centers = []
        for entry in entries:
            row = obj(entry, name)
            required = {"label", "sentence"}
            if name in MEASUREMENTS:
                required.add("mm")
            keys(row, required, name)
            labels.append(string(row["label"], "label"))
            sentences.append(string(row["sentence"], "sentence"))
            if name in MEASUREMENTS:
                centers.append(real(row["mm"], "mm"))
        unique(labels, name)
        unique(sentences, "sentence")
        if len(labels) < 2:
            raise ValueError(f"{name} requires multiple values")
        if name in ("perforation", "restoration") and len(labels) != 2:
            raise ValueError(f"{name} requires two levels")
        if centers and (centers[0] < 0 or any(a >= b for a, b in zip(centers, centers[1:]))):
            raise ValueError("millimetre centers must increase strictly")
        return cls(name, tuple(labels), tuple(sentences), tuple(centers))

    def target(self, value: object) -> Tensor:
        distribution = torch.zeros(len(self.labels))
        if value is None:
            return distribution
        if not self.centers:
            label = string(value, self.name)
            if label not in self.labels:
                raise ValueError(f"unknown value for {self.name}")
            distribution[self.labels.index(label)] = 1.0
            return distribution
        distance = real(value, self.name)
        if distance < 0:
            raise ValueError("negative measurement")
        if distance <= self.centers[0]:
            distribution[0] = 1
        elif distance >= self.centers[-1]:
            distribution[-1] = 1
        else:
            upper = next(i for i, center in enumerate(self.centers) if center >= distance)
            low = self.centers[upper - 1]
            weight = (distance - low) / (self.centers[upper] - low)
            distribution[upper] = weight
            distribution[upper - 1] = 1 - weight
        return distribution


@dataclass(frozen=True)
class Ontology:
    traits: tuple[Trait, ...]
    embeddings: Tensor
    contradictions: Tensor
    encoder: str

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(trait.labels) for trait in self.traits)

    @classmethod
    def load(cls, path: Path) -> Ontology:
        spec = read_object(path)
        keys(
            spec,
            {"traits", "embeddings", "sentences", "contradictions", "text_encoder"},
            "ontology",
        )
        table = obj(spec["traits"], "traits")
        keys(table, set(TRAITS), "traits")
        traits = tuple(Trait.read(name, table[name]) for name in TRAITS)
        sentences = [s for trait in traits for s in trait.sentences]
        unique(sentences, "prompt across traits")
        if sentences != spec["sentences"]:
            raise ValueError("prompt embedding order differs from trait order")
        array = np.load(local_path(path.parent, spec["embeddings"]), allow_pickle=False)
        if array.ndim != 2 or len(array) != len(sentences) or array.shape[1] < 2:
            raise ValueError("embedding matrix dimensions do not match library")
        features = torch.as_tensor(array, dtype=torch.float32)
        if not features.isfinite().all() or features.norm(dim=1).min() <= 0:
            raise ValueError("invalid sentence embeddings")
        costs = torch.tensor(spec["contradictions"], dtype=torch.float32)
        shape = (len(traits[0].labels), len(traits[2].labels))
        if costs.shape != shape or not torch.all((costs >= 0) & (costs <= 1)):
            raise ValueError("contradiction costs require a depth by wall matrix in [0,1]")
        if costs.min() == costs.max():
            raise ValueError("consistency requires at least two distinct costs")
        return cls(traits, features, costs, string(spec["text_encoder"], "encoder"))

    def targets(self, attributes: dict[str, Any]) -> Tensor:
        if not attributes.keys() <= set(TRAITS):
            raise ValueError("unknown target attribute")
        return torch.cat([t.target(attributes.get(t.name)) for t in self.traits])
