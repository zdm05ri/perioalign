from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mapping import pool_views
from .phenotype import Ontology
from .projections import ProjectionBatch
from .radiograph_vit import ImageTower
from .recipe import Recipe


class ConvPair(nn.Module):
    def __init__(self, channels: int, out_channels: int) -> None:
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.ReLU(),
        )

    def forward(self, pixels: Tensor) -> Tensor:
        output: Tensor = self.path(pixels)
        return output


class UpBlock(nn.Module):
    def __init__(self, channels: int, skip: int) -> None:
        super().__init__()
        self.restore = nn.ConvTranspose2d(channels, skip, 2, stride=2)
        self.combine = ConvPair(2 * skip, skip)

    def forward(self, deep: Tensor, lateral: Tensor) -> Tensor:
        raised = self.restore(deep)
        if raised.shape[-2:] != lateral.shape[-2:]:
            raised = F.interpolate(
                raised, size=lateral.shape[-2:], mode="bilinear", align_corners=False
            )
        result: Tensor = self.combine(torch.cat((lateral, raised), dim=1))
        return result


class ProjectionUNet(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.surface = ConvPair(1, width)
        self.middle = ConvPair(width, 2 * width)
        self.deep = ConvPair(2 * width, 4 * width)
        self.recover_middle = UpBlock(4 * width, 2 * width)
        self.recover_surface = UpBlock(2 * width, width)

    def forward(self, pixels: Tensor) -> Tensor:
        if min(pixels.shape[-2:]) < 4:
            raise ValueError("projection too small for two pooling stages")
        surface = self.surface(pixels)
        middle = self.middle(F.max_pool2d(surface, 2))
        deep = self.deep(F.max_pool2d(middle, 2))
        merged = self.recover_middle(deep, middle)
        high = self.recover_surface(merged, surface)
        result: Tensor = high.flatten(2).transpose(1, 2)
        return result


class VisualPrompt(nn.Module):
    def __init__(self, cfg: Recipe, base: dict[str, Tensor], length: int) -> None:
        super().__init__()
        self.trunk = ImageTower(cfg, adaptation=False)
        self.trunk.load_base(base)
        self.trunk.requires_grad_(False)
        self.tokens = nn.Parameter(torch.empty(1, length, cfg.width))
        nn.init.trunc_normal_(self.tokens, std=0.02)

    def forward(self, image: Tensor) -> Tensor:
        patches = self.trunk.patch_tokens(image)
        prefix = self.tokens.expand(len(image), -1, -1)
        sequence = self.trunk.encode(torch.cat((prefix, patches), dim=1))
        return sequence[:, 1 + self.tokens.shape[1] :]


@dataclass(frozen=True)
class ComparatorOutput:
    measurements: Tensor
    levels: Tensor


class ToothComparator(nn.Module):
    def __init__(
        self, name: str, cfg: Recipe, bank: Ontology, base: dict[str, Tensor], capacity: int
    ) -> None:
        super().__init__()
        if capacity < 1:
            raise ValueError("baseline capacity must be positive")
        self.side = cfg.image_size // cfg.patch
        self.visual: nn.Module
        dimension = cfg.width
        if name == "unet":
            self.visual = ProjectionUNet(capacity)
            self.side = cfg.image_size
            dimension = capacity
        elif name == "prompt_regression":
            self.visual = VisualPrompt(cfg, base, capacity)
        elif name == "vit_linear":
            tower = ImageTower(cfg, adaptation=False)
            tower.load_base(base)
            self.visual = tower.requires_grad_(False)
        else:
            raise ValueError("unknown trainable comparator")
        self.has_prefix = name == "vit_linear"
        self.millimeters = nn.Linear(dimension, 2)
        self.phenotypes = nn.Linear(dimension, sum(bank.sizes[2:]))

    def forward(self, batch: ProjectionBatch) -> ComparatorOutput:
        patches = self.visual(batch.images)
        if self.has_prefix:
            patches = patches[:, 1:]
        features = pool_views(patches, batch.regions, batch.owner, len(batch.targets), self.side)
        return ComparatorOutput(F.softplus(self.millimeters(features)), self.phenotypes(features))


class ToothPrototypes(nn.Module):
    sums: Tensor
    mass: Tensor

    def __init__(self, cfg: Recipe, bank: Ontology, base: dict[str, Tensor]) -> None:
        super().__init__()
        self.trunk = ImageTower(cfg, adaptation=False)
        self.trunk.load_base(base)
        self.trunk.requires_grad_(False)
        self.sizes = bank.sizes
        self.register_buffer("sums", torch.zeros(sum(self.sizes), cfg.width))
        self.register_buffer("mass", torch.zeros(sum(self.sizes)))

    def representations(self, batch: ProjectionBatch) -> Tensor:
        features = self.trunk(batch.images)[:, 1:]
        return pool_views(features, batch.regions, batch.owner, len(batch.targets), self.trunk.side)

    @torch.no_grad()
    def observe(self, batch: ProjectionBatch) -> None:
        region = self.representations(batch)
        self.sums.add_(batch.targets.T @ region)
        self.mass.add_(batch.targets.sum(0))

    def forward(self, batch: ProjectionBatch) -> Tensor:
        for group in torch.split(self.mass, list(self.sizes)):
            if group.max() <= 0:
                raise ValueError("prototype support missing an entire attribute")
        centers = self.sums / self.mass.clamp_min(1e-12)[:, None]
        distances = torch.cdist(self.representations(batch), centers).square()
        return (-distances).masked_fill(self.mass[None, :] <= 0, -torch.inf)
