from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .radiograph_vit import ImageTower
from .recipe import Recipe


def sample_mask(
    batch: int, length: int, visible_fraction: float, device: torch.device
) -> tuple[Tensor, Tensor]:
    if not 0 < visible_fraction < 1 or length < 2:
        raise ValueError("reconstruction needs visible and hidden patches")
    visible = min(length - 1, max(1, round(visible_fraction * length)))
    permutation = torch.rand(batch, length, device=device).argsort(-1)
    return permutation[:, :visible], permutation[:, visible:]


def take_patches(patches: Tensor, idx: Tensor) -> Tensor:
    return patches.gather(1, idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1]))


def patch_pixels(image: Tensor, patch: int) -> Tensor:
    return F.unfold(image, kernel_size=patch, stride=patch).transpose(1, 2)


class MaskedReconstruction(nn.Module):
    def __init__(self, cfg: Recipe) -> None:
        super().__init__()
        self.mask = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.decode = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            cfg.width * cfg.expansion,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.pixels = nn.Linear(cfg.width, cfg.patch**2)

    def forward(self, tower: ImageTower, image: Tensor, visible_fraction: float) -> Tensor:
        tokens = tower.patch_tokens(image)
        visible, hidden = sample_mask(
            tokens.shape[0], tokens.shape[1], visible_fraction, tokens.device
        )
        memory = tower.encode(take_patches(tokens, visible))[:, 1:]
        context = self.mask.expand_as(tokens).scatter(
            1, visible.unsqueeze(-1).expand_as(memory), memory
        )
        decoded = self.decode(context + tower.position[:, 1:])
        predicted = self.pixels(take_patches(decoded, hidden))
        target = take_patches(patch_pixels(image, tower.patch), hidden)
        centered = target - target.mean(dim=-1, keepdim=True)
        normalized = centered / (target.var(dim=-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
        return F.mse_loss(predicted, normalized)


@dataclass
class SelfSupervisedLoss:
    reconstruction: Tensor
    distillation: Tensor
    teacher_center: Tensor


class RadiographPretraining(nn.Module):
    center: Tensor

    def __init__(self, cfg: Recipe, base: dict[str, Tensor], prototypes: int) -> None:
        super().__init__()
        if prototypes < 2:
            raise ValueError("distillation requires at least two prototypes")
        self.student = ImageTower(cfg, adaptation=False)
        self.student.load_base(base)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False)
        self.student_head = nn.Sequential(
            nn.Linear(cfg.width, cfg.width), nn.GELU(), nn.Linear(cfg.width, prototypes)
        )
        self.teacher_head = copy.deepcopy(self.student_head).requires_grad_(False)
        self.masked = MaskedReconstruction(cfg)
        self.register_buffer("center", torch.zeros(1, prototypes))

    def forward(
        self,
        first: Tensor,
        second: Tensor,
        fraction: float,
        student_temp: float,
        teacher_temp: float,
    ) -> SelfSupervisedLoss:
        if min(student_temp, teacher_temp) <= 0:
            raise ValueError("distillation temperatures must be positive")
        joined = torch.cat((first, second))
        student = self.student_head(self.student(joined)[:, 0])
        with torch.no_grad():
            teacher = self.teacher_head(self.teacher(joined)[:, 0])
            first_target, second_target = (
                ((teacher - self.center) / teacher_temp).softmax(-1).chunk(2)
            )
        log_probability = (student / student_temp).log_softmax(-1)
        opposite = torch.cat((second_target, first_target))
        distillation = -(log_probability * opposite).sum(-1).mean()
        reconstruction = self.masked(self.student, first, fraction)
        return SelfSupervisedLoss(reconstruction, distillation, teacher.mean(0, keepdim=True))

    @torch.no_grad()
    def update_teacher(self, center: Tensor, momentum: float, center_momentum: float) -> None:
        if not (0 <= momentum < 1 and 0 <= center_momentum < 1):
            raise ValueError("EMA coefficients must be in [0,1)")
        for target, source in (
            (self.teacher, self.student),
            (self.teacher_head, self.student_head),
        ):
            for remote, local in zip(target.parameters(), source.parameters(), strict=True):
                remote.lerp_(local, 1 - momentum)
        self.center.lerp_(center, 1 - center_momentum)
