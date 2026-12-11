from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .accrual import Tooth, partition, read_manifest
from .comparators import ComparatorOutput, ToothComparator, ToothPrototypes
from .heldout import per_trait_scores
from .metric_core import mean_absolute_error
from .phenotype import Ontology
from .projections import ProjectionSet, collate_teeth
from .recipe import Recipe
from .state import atomic_state, set_seed, tensor_state


def supervised_loss(
    prediction: ComparatorOutput,
    distances: Tensor,
    targets: Tensor,
    categorical_sizes: tuple[int, ...],
) -> Tensor:
    known = distances.isfinite()
    loss = prediction.measurements.sum() * 0
    count = 0
    if known.any():
        loss = loss + F.smooth_l1_loss(
            prediction.measurements[known], distances[known], reduction="sum"
        )
        count += int(known.sum())
    scores = torch.split(prediction.levels, list(categorical_sizes), dim=1)
    groups = torch.split(targets, list(categorical_sizes), dim=1)
    for logits, labels in zip(scores, groups, strict=True):
        present = labels.sum(1) > 0
        loss = loss - (labels[present] * logits[present].log_softmax(1)).sum()
        count += int(present.sum())
    if not count:
        raise ValueError("supervised comparator batch has no reference attributes")
    return loss / count


def measurements(rows: tuple[Tooth, ...], device: torch.device) -> Tensor:
    return torch.tensor(
        [
            [
                float("nan") if r.attributes.get(k) is None else r.attributes[k]
                for k in ("depth", "width")
            ]
            for r in rows
        ],
        device=device,
        dtype=torch.float32,
    )


@torch.no_grad()
def score_comparator(
    model: ToothComparator,
    rows: tuple[Tooth, ...],
    bank: Ontology,
    cfg: Recipe,
    device: torch.device,
    positive_furcation: set[str],
) -> dict[str, Any]:
    dataset = ProjectionSet(rows, bank, cfg.image_size, cfg.vocabulary, cfg.note_limit)
    batches = DataLoader(dataset, batch_size=cfg.batch, collate_fn=collate_teeth)
    values = []
    levels = []
    for batch in batches:
        prediction = model(batch.on(device))
        values.append(prediction.measurements.cpu())
        levels.append(prediction.levels.cpu())
    est = torch.cat(values)
    discrete = []
    for i, trait in enumerate(bank.traits[:2]):
        centers = torch.tensor(trait.centers)
        indices = (est[:, i, None] - centers[None, :]).abs().argmin(1)
        discrete.append(F.one_hot(indices, len(centers)).float())
    logits = torch.cat([*discrete, torch.cat(levels)], dim=1)
    scores = per_trait_scores(bank, rows, logits, positive_furcation)
    ref = measurements(rows, torch.device("cpu"))
    for i, trait in enumerate(bank.traits[:2]):
        valid = ref[:, i].isfinite()
        if valid.any():
            scores[trait.name]["mae_mm"] = mean_absolute_error(
                ref[valid, i].tolist(), est[valid, i].tolist()
            )
    return scores


def train_comparator(
    name: str,
    cfg: Recipe,
    bank: Ontology,
    base: dict[str, Tensor],
    capacity: int,
    rows: tuple[Tooth, ...],
    device: torch.device,
) -> tuple[ToothComparator, int]:
    dataset = ProjectionSet(rows, bank, cfg.image_size, cfg.vocabulary, cfg.note_limit)
    model = ToothComparator(name, cfg, bank, base, capacity).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.decay
    )
    mm = measurements(rows, device)
    count = 0
    for _ in range(cfg.epochs):
        order = torch.randperm(len(dataset))
        for ids in torch.split(order, cfg.batch):
            batch = collate_teeth([dataset[int(i)] for i in ids]).on(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            offset = sum(bank.sizes[:2])
            loss = supervised_loss(output, mm[ids], batch.targets[:, offset:], bank.sizes[2:])
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            count += 1
    return model, count


def comparison_experiment(
    cfg: Recipe,
    name: str,
    manifest: Path,
    ontology: Path,
    base_path: Path,
    output: Path,
    device: torch.device,
    involved: set[str],
    capacity: int,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("comparator state already exists")
    set_seed(cfg.seed)
    split = partition(read_manifest(manifest), cfg.budget)
    if not split.held_out:
        raise ValueError("comparison requires independent held-out teeth")
    bank = Ontology.load(ontology)
    base = tensor_state(base_path)
    steps = 0
    if name == "prototype":
        prototype = ToothPrototypes(cfg, bank, base).to(device)
        for_design = ProjectionSet(
            split.adaptation, bank, cfg.image_size, cfg.vocabulary, cfg.note_limit
        )
        for batch in DataLoader(for_design, batch_size=cfg.batch, collate_fn=collate_teeth):
            prototype.observe(batch.on(device))
        evaluation = ProjectionSet(
            split.held_out, bank, cfg.image_size, cfg.vocabulary, cfg.note_limit
        )
        with torch.no_grad():
            logits = torch.cat(
                [
                    prototype(b.on(device)).cpu()
                    for b in DataLoader(evaluation, batch_size=cfg.batch, collate_fn=collate_teeth)
                ]
            )
        metrics = per_trait_scores(bank, split.held_out, logits, involved)
        weights = prototype.state_dict()
    else:
        model, steps = train_comparator(name, cfg, bank, base, capacity, split.adaptation, device)
        metrics = score_comparator(model.eval(), split.held_out, bank, cfg, device, involved)
        weights = model.state_dict()
    atomic_state(
        output, {"comparator": name, "weights": weights, "seed": cfg.seed, "updates": steps}
    )
    return {
        "variant": name,
        "optimization_steps": steps,
        "counts": split.counts(),
        "metrics": metrics,
    }
