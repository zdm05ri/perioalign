from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .accrual import Tooth, partition, read_manifest
from .mapping import DefectMapper
from .metric_core import accuracy, auc, mean_absolute_error
from .phenotype import MEASUREMENTS, Ontology
from .projections import ProjectionSet, collate_teeth
from .recipe import Recipe
from .state import evaluation_scope


def per_trait_scores(
    bank: Ontology, rows: tuple[Tooth, ...], pooled: Tensor, positive_furcation: set[str]
) -> dict[str, Any]:
    if pooled.shape != (len(rows), sum(bank.sizes)):
        raise ValueError("prediction matrix does not match evaluation set")
    levels = set(bank.traits[3].labels)
    if not positive_furcation or not positive_furcation < levels:
        raise ValueError("furcation needs defined involved and uninvolved levels")
    output: dict[str, Any] = {}
    for trait, logits in zip(bank.traits, torch.split(pooled, list(bank.sizes), 1), strict=True):
        idx = [i for i, r in enumerate(rows) if r.target_attributes.get(trait.name) is not None]
        result: dict[str, Any] = {"observed": len(idx), "missing": len(rows) - len(idx)}
        if idx:
            truth = [rows[i].target_attributes[trait.name] for i in idx]
            probabilities = logits[idx].softmax(-1)
            if trait.name in MEASUREMENTS:
                expected = probabilities @ torch.tensor(trait.centers)
                result["mae_mm"] = mean_absolute_error(truth, expected.tolist())
            else:
                labels = [trait.labels.index(value) for value in truth]
                result["accuracy"] = accuracy(labels, probabilities.argmax(-1).tolist())
                if trait.name == "furcation":
                    cols = [i for i, k in enumerate(trait.labels) if k in positive_furcation]
                    scores = probabilities[:, cols].sum(1).tolist()
                    flags = [k in positive_furcation for k in truth]
                    result["auc"] = auc(flags, scores) if len(set(flags)) == 2 else None
        output[trait.name] = result
    depth, _, walls, *_ = torch.split(pooled, list(bank.sizes), 1)
    predicted_cost = bank.contradictions[depth.argmax(1), walls.argmax(1)]
    output["mean_contradiction_cost"] = float(predicted_cost.mean())
    return output


@torch.no_grad()
def evaluate_weights(
    cfg: Recipe,
    manifest: Path,
    ontology: Path,
    state_path: Path,
    device: torch.device,
    positive_furcation: set[str],
    common_patients: frozenset[str] | None = None,
    development_manifest: Path | None = None,
) -> dict[str, Any]:
    bank = Ontology.load(ontology)
    saved = torch.load(state_path, weights_only=True, map_location="cpu")
    if saved["evaluation_scope"] != evaluation_scope(
        cfg, development_manifest or manifest, ontology
    ):
        raise ValueError("evaluation recipe, manifest or ontology differs from training")
    model = DefectMapper(cfg, bank)
    original = {k: v.clone() for k, v in model.named_buffers()}
    model.load_state_dict(saved["model"])
    if any(not torch.equal(value, original[name]) for name, value in model.named_buffers()):
        raise ValueError("evaluation ontology differs from training")
    model.eval().to(device)
    records = read_manifest(manifest)
    if development_manifest is None:
        full = partition(records, cfg.budget)
        evaluation = (*full.held_out, *full.transport)
    else:
        if any(r.window == "mapping" or r.study is None for r in records):
            raise ValueError(
                "separate transport data require linked later, silent or extension observations"
            )
        original_patients = {
            r.patient for r in read_manifest(development_manifest) if r.window == "mapping"
        }
        if any(r.patient in original_patients for r in records):
            raise ValueError("transport patient overlaps the development cohort")
        evaluation = tuple(records)
    groups: dict[str, list[Tooth]] = defaultdict(list)
    for r in evaluation:
        if common_patients is not None and (
            r.window != "mapping" or r.patient not in common_patients
        ):
            continue
        groups["held_out" if r.window == "mapping" else r.window].append(r)
    result = {}
    for name, rows in groups.items():
        data = ProjectionSet(tuple(rows), bank, cfg.image_size, cfg.vocabulary, cfg.note_limit)
        batches = DataLoader(data, batch_size=cfg.batch, collate_fn=collate_teeth)
        logits = torch.cat([model(b.on(device)).traits.cpu() for b in batches])
        result[name] = {
            "patients": len({r.patient for r in rows}),
            "teeth": len(rows),
            "eligible_reference_teeth": (
                sum(r.usable_reference for r in rows) if rows[0].study is not None else None
            ),
            "metrics": per_trait_scores(bank, tuple(rows), logits, positive_furcation),
        }
    return result
