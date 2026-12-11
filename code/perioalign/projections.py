from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .accrual import WALL_CLASSES, Tooth, View
from .phenotype import Ontology


def grayscale(path: Path) -> Tensor:
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            array = np.asarray(image).copy()
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError("radiographs and region masks must be scalar planes")
    result = torch.tensor(array.astype(np.float32))
    if not result.isfinite().all():
        raise ValueError("image plane contains nonfinite values")
    return result


def prepare_view(view: View, size: int) -> tuple[Tensor, Tensor]:
    pixels = grayscale(view.radiograph)
    mask = grayscale(view.region)
    if mask.shape != pixels.shape:
        raise ValueError("tooth region and radiograph dimensions differ")
    if mask.min() < 0 or not mask.any():
        raise ValueError("tooth region must have positive support")
    lo, hi = torch.quantile(pixels, torch.tensor([0.01, 0.99])).unbind()
    if hi <= lo:
        lo, hi = pixels.min(), pixels.max()
    if hi <= lo:
        raise ValueError("radiograph has no intensity variation")
    pixels = ((pixels - lo) / (hi - lo)).clamp(0, 1)
    mask = (mask > 0).float()
    h, w = pixels.shape
    ratio = size / max(h, w)
    resized = [max(1, round(h * ratio)), max(1, round(w * ratio))]
    plane = torch.nn.functional.interpolate(
        pixels[None, None], resized, mode="bilinear", align_corners=False, antialias=True
    )[0]
    support = torch.nn.functional.interpolate(mask[None, None], resized, mode="area")[0]
    left = (size - resized[1]) // 2
    top = (size - resized[0]) // 2
    borders = (left, size - resized[1] - left, top, size - resized[0] - top)
    return torch.nn.functional.pad(plane, borders), torch.nn.functional.pad(support, borders)


@dataclass(frozen=True)
class ToothSample:
    images: Tensor
    regions: Tensor
    target: Tensor
    tokens: Tensor
    sentence: Tensor
    paired: bool
    patient: str
    tooth: str


class ProjectionSet(Dataset[ToothSample]):
    def __init__(
        self,
        records: tuple[Tooth, ...],
        bank: Ontology,
        size: int,
        vocabulary: int,
        max_tokens: int,
    ) -> None:
        if records and records[0].study is not None and bank.traits[2].labels != WALL_CLASSES:
            raise ValueError("the study wall endpoint requires ordered one, two, three classes")
        self.records = records
        self.bank = bank
        self.size = size
        self.vocabulary = vocabulary
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> ToothSample:
        row = self.records[index]
        pairs = [prepare_view(view, self.size) for view in row.views]
        sentence = torch.zeros(self.bank.embeddings.shape[1])
        paired = row.note_embedding is not None
        if row.note_embedding is not None:
            array = np.load(row.note_embedding, allow_pickle=False)
            vector = torch.as_tensor(array, dtype=torch.float32)
            if vector.shape != sentence.shape or not vector.isfinite().all() or vector.norm() == 0:
                raise ValueError("invalid note embedding")
            sentence = vector
        tokens = torch.tensor(row.note_tokens, dtype=torch.long)
        if len(tokens) > self.max_tokens or (tokens >= self.vocabulary).any():
            raise ValueError("note exceeds configured vocabulary or token limit")
        return ToothSample(
            torch.stack([p[0] for p in pairs]),
            torch.stack([p[1] for p in pairs]),
            self.bank.targets(row.target_attributes),
            tokens,
            sentence,
            paired,
            row.patient,
            row.tooth,
        )


@dataclass(frozen=True)
class ProjectionBatch:
    images: Tensor
    regions: Tensor
    owner: Tensor
    targets: Tensor
    tokens: Tensor
    sentences: Tensor
    paired: Tensor

    def on(self, device: torch.device) -> ProjectionBatch:
        return ProjectionBatch(
            self.images.to(device),
            self.regions.to(device),
            self.owner.to(device),
            self.targets.to(device),
            self.tokens.to(device),
            self.sentences.to(device),
            self.paired.to(device),
        )


def collate_teeth(samples: list[ToothSample]) -> ProjectionBatch:
    if not samples:
        raise ValueError("cannot batch an empty tooth list")
    width = max(2, max(len(s.tokens) for s in samples))
    tokens = torch.zeros(len(samples), width, dtype=torch.long)
    owners = []
    for i, sample in enumerate(samples):
        owners.append(torch.full((len(sample.images),), i, dtype=torch.long))
        tokens[i, : len(sample.tokens)] = sample.tokens
    return ProjectionBatch(
        torch.cat([s.images for s in samples]),
        torch.cat([s.regions for s in samples]),
        torch.cat(owners),
        torch.stack([s.target for s in samples]),
        tokens,
        torch.stack([s.sentence for s in samples]),
        torch.tensor([s.paired for s in samples]),
    )
