from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .phenotype import MEASUREMENTS, Ontology
from .projections import ProjectionBatch
from .radiograph_vit import ImageTower
from .recipe import Recipe


class SentenceBank(nn.Module):
    sentences: Tensor

    def __init__(self, bank: Ontology, temperature: float) -> None:
        super().__init__()
        self.sizes = bank.sizes
        self.register_buffer("sentences", bank.embeddings.clone())
        self.temperature = temperature
        self.neighbour = nn.Parameter(torch.zeros(len(MEASUREMENTS)))

    def classifiers(self) -> Tensor:
        parts = list(torch.split(self.sentences, list(self.sizes)))
        for i in range(len(MEASUREMENTS)):
            values = parts[i]
            left = torch.cat((values[:1], values[:-1]))
            right = torch.cat((values[1:], values[-1:]))
            mix = self.neighbour[i].sigmoid() / 2
            parts[i] = (1 - mix) * values + mix * (left + right) / 2
        return F.normalize(torch.cat(parts), dim=-1)

    def forward(self, spatial: Tensor) -> Tensor:
        return F.normalize(spatial, dim=-1) @ self.classifiers().T / self.temperature


class NoteWriter(nn.Module):
    def __init__(self, dimension: int, cfg: Recipe) -> None:
        super().__init__()
        self.condition = nn.Linear(dimension, cfg.decoder_width)
        self.embedding = nn.Embedding(cfg.vocabulary, cfg.decoder_width, padding_idx=0)
        self.recurrent = nn.GRU(cfg.decoder_width, cfg.decoder_width, batch_first=True)
        self.readout = nn.Linear(cfg.decoder_width, cfg.vocabulary)

    def forward(self, pooled: Tensor, prefix: Tensor) -> Tensor:
        hidden = self.condition(pooled).tanh().unsqueeze(0)
        decoded, _ = self.recurrent(self.embedding(prefix), hidden)
        result: Tensor = self.readout(decoded)
        return result


def pool_views(features: Tensor, regions: Tensor, owner: Tensor, count: int, side: int) -> Tensor:
    weight = F.adaptive_avg_pool2d(regions, (side, side)).flatten(1)
    if features.shape[:2] != weight.shape:
        raise ValueError("region weights and spatial features differ")
    normalizer = weight.sum(1, keepdim=True)
    if (normalizer <= 0).any():
        raise ValueError("empty tooth support")
    values = ((weight / normalizer).unsqueeze(-1) * features).sum(1)
    pooled = values.new_zeros((count, values.shape[-1])).index_add(0, owner, values)
    repeats = torch.bincount(owner, minlength=count)
    if (repeats == 0).any():
        raise ValueError("tooth has no projection")
    return pooled / repeats.unsqueeze(1)


@dataclass
class MapOutput:
    dense: Tensor
    traits: Tensor
    latent: Tensor
    language: Tensor | None


class DefectMapper(nn.Module):
    costs: Tensor

    def __init__(self, cfg: Recipe, bank: Ontology) -> None:
        super().__init__()
        dimension = bank.embeddings.shape[-1]
        self.tower = ImageTower(cfg, adaptation=True)
        self.align = nn.Linear(cfg.width, dimension)
        self.classify: nn.Module
        if cfg.variant == "dense":
            self.classify = nn.Linear(dimension, sum(bank.sizes))
        else:
            self.classify = SentenceBank(bank, cfg.temperature)
        self.writer = None if cfg.variant == "no_description" else NoteWriter(dimension, cfg)
        self.register_buffer("costs", bank.contradictions.clone())

    def forward(self, batch: ProjectionBatch) -> MapOutput:
        patches = self.align(self.tower(batch.images)[:, 1:])
        dense = self.classify(patches)
        count = batch.targets.shape[0]
        aggregation = torch.cat((patches, dense), dim=-1)
        means = pool_views(aggregation, batch.regions, batch.owner, count, self.tower.side)
        latent, traits = torch.split(means, [patches.shape[-1], dense.shape[-1]], dim=-1)
        words = self.writer(latent, batch.tokens[:, :-1]) if self.writer is not None else None
        return MapOutput(dense, traits, latent, words)
