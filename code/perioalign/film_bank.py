from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .projections import grayscale
from .radiograph_ssl import RadiographPretraining
from .recipe import Recipe
from .state import atomic_state, set_seed, tensor_state
from .values import integer, keys, local_path, obj, read_object, real, string


@dataclass(frozen=True)
class Film:
    path: Path
    study_key: str
    site: str


def film_index(path: Path, forbidden: set[str]) -> tuple[Film, ...]:
    films = []
    paths = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = obj(json.loads(line), "film")
            keys(row, {"radiograph", "patient", "site"}, "film")
            image = local_path(path.parent, row["radiograph"])
            study_key = string(row["patient"], "patient")
            if study_key in forbidden:
                raise ValueError("unlabelled training patient also appears in an evaluation cohort")
            if image in paths:
                raise ValueError("duplicate unlabelled image")
            paths.add(image)
            site = string(row["site"], "site")
            if site not in ("A", "B", "C", "D"):
                raise ValueError("unknown pretraining site")
            films.append(Film(image, study_key, site))
    if not films:
        raise ValueError("no films to pretrain on")
    return tuple(films)


class FilmPairs(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, films: tuple[Film, ...], size: int, min_fraction: float) -> None:
        self.films = films
        self.size = size
        self.min_fraction = min_fraction

    def __len__(self) -> int:
        return len(self.films)

    def crop(self, plane: Tensor) -> Tensor:
        h, w = plane.shape
        fraction = float(torch.empty(()).uniform_(self.min_fraction, 1))
        ch, cw = max(1, round(h * fraction)), max(1, round(w * fraction))
        y = int(torch.randint(h - ch + 1, ()))
        x = int(torch.randint(w - cw + 1, ()))
        crop = plane[y : y + ch, x : x + cw]
        image = F.interpolate(
            crop[None, None],
            size=(self.size, self.size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]
        contrast = torch.empty(()).uniform_(0.85, 1.15)
        return ((image - 0.5) * contrast + 0.5).clamp(0, 1)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        plane = grayscale(self.films[index].path)
        low, high = plane.min(), plane.max()
        if low == high:
            raise ValueError("unlabelled film has no contrast")
        plane = (plane - low) / (high - low)
        return self.crop(plane), self.crop(plane)


@dataclass(frozen=True)
class FilmRecipe:
    prototypes: int
    visible_fraction: float
    crop_min: float
    student_temp: float
    teacher_temp: float
    ema: float
    center_ema: float
    reconstruction_weight: float
    epochs: int

    @classmethod
    def load(cls, path: Path) -> FilmRecipe:
        data = read_object(path)
        keys(data, set(cls.__dataclass_fields__), "film recipe")
        for name in ("crop_min", "visible_fraction", "ema", "center_ema"):
            if not 0 < real(data[name], name) < 1:
                raise ValueError(f"{name} must lie between zero and one")
        for name in ("student_temp", "teacher_temp", "reconstruction_weight"):
            if real(data[name], name) <= 0:
                raise ValueError(f"{name} must be positive")
        integer(data["prototypes"], "prototypes", 2)
        integer(data["epochs"], "epochs", 1)
        return cls(**data)


def continue_visual(
    cfg: Recipe,
    settings: FilmRecipe,
    films: tuple[Film, ...],
    base: Path,
    output: Path,
    device: torch.device,
) -> dict[str, float | int]:
    if output.exists():
        raise FileExistsError("visual training destination already exists")
    set_seed(cfg.seed)
    pairs = FilmPairs(films, cfg.image_size, settings.crop_min)
    loader = DataLoader(pairs, batch_size=cfg.batch, shuffle=True)
    net = RadiographPretraining(cfg, tensor_state(base), settings.prototypes).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.decay
    )
    updates = 0
    total = 0.0
    for _ in range(settings.epochs):
        for a, b in loader:
            optimizer.zero_grad(set_to_none=True)
            parts = net(
                a.to(device),
                b.to(device),
                settings.visible_fraction,
                settings.student_temp,
                settings.teacher_temp,
            )
            loss = parts.distillation + settings.reconstruction_weight * parts.reconstruction
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            net.update_teacher(parts.teacher_center, settings.ema, settings.center_ema)
            updates += 1
            total += float(loss.detach())
    atomic_state(output, net.student.state_dict())
    return {"updates": updates, "images": len(films), "mean_training_loss": total / updates}
