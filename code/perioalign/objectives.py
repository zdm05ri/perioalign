from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .mapping import MapOutput
from .phenotype import ORDERED, TRAITS
from .projections import ProjectionBatch
from .recipe import Recipe


def phenotype_fit(logits: Tensor, labels: Tensor, sizes: tuple[int, ...], ordinal: float) -> Tensor:
    sums = logits.sum() * 0
    count = 0
    for name, scores, targets in zip(
        TRAITS,
        torch.split(logits, list(sizes), 1),
        torch.split(labels, list(sizes), 1),
        strict=True,
    ):
        present = targets.sum(dim=1) > 0
        if not present.any():
            continue
        target = targets[present]
        score = scores[present]
        row_loss = -(target * score.log_softmax(-1)).sum(-1)
        if name in ORDERED:
            difference = score.softmax(-1).cumsum(-1) - target.cumsum(-1)
            row_loss = row_loss + ordinal * difference[:, :-1].abs().mean(-1)
        sums = sums + row_loss.sum()
        count += len(target)
    return sums / max(count, 1)


def region_note_match(
    features: Tensor, notes: Tensor, selected: Tensor, temperature: float
) -> Tensor:
    if not selected.any():
        return features.sum() * 0
    image = F.normalize(features[selected], dim=1)
    text = F.normalize(notes[selected], dim=1)
    positive = 1 - (image * text).sum(1).mean()
    similarity = image @ text.T / temperature
    same_sentence = (text[:, None] == text[None, :]).all(dim=-1)
    logits = similarity.masked_fill(~same_sentence, -torch.inf)
    forward = similarity.logsumexp(dim=1) - logits.logsumexp(dim=1)
    reverse = similarity.logsumexp(dim=0) - logits.logsumexp(dim=0)
    return positive + 0.5 * (forward.mean() + reverse.mean())


def wall_depth_cost(logits: Tensor, sizes: tuple[int, ...], costs: Tensor) -> Tensor:
    parts = torch.split(logits, list(sizes), 1)
    depth = parts[0].softmax(-1)
    walls = parts[2].softmax(-1)
    return ((depth @ costs) * walls).sum(-1).mean()


def token_loss(predictions: Tensor | None, tokens: Tensor, anchor: Tensor) -> Tensor:
    if predictions is None:
        return anchor.sum() * 0
    target = tokens[:, 1:]
    known = target != 0
    if not known.any():
        return predictions.sum() * 0
    return F.cross_entropy(predictions[known], target[known])


@dataclass
class Terms:
    matching: Tensor
    consistency: Tensor
    description: Tensor
    total: Tensor


def objective(
    output: MapOutput, batch: ProjectionBatch, cfg: Recipe, sizes: tuple[int, ...], costs: Tensor
) -> Terms:
    fit = phenotype_fit(output.traits, batch.targets, sizes, cfg.ordinal_weight)
    matching = fit
    if cfg.variant != "no_alignment":
        matching = matching + region_note_match(
            output.latent, batch.sentences, batch.paired, cfg.temperature
        )
    consistency = (
        wall_depth_cost(output.traits, sizes, costs) if cfg.variant != "no_ordinal" else fit * 0
    )
    description = token_loss(output.language, batch.tokens, output.latent)
    total = matching + cfg.contradiction_weight * consistency + cfg.text_weight * description
    return Terms(matching, consistency, description, total)
