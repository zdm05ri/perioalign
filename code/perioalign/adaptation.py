from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .accrual import Partition, partition, read_manifest
from .mapping import DefectMapper
from .objectives import objective
from .phenotype import Ontology
from .projections import ProjectionSet, collate_teeth
from .ranks import EpochBatches, Workers, process_group
from .recipe import Recipe
from .report_corpus import initialize_writer
from .state import digest, evaluation_scope, resume_epoch, save_epoch, set_seed, tensor_state


@dataclass(frozen=True)
class TrainingSummary:
    epochs: int
    updates: int
    last_loss: float | None
    partition_counts: dict[str, dict[str, int]]


def training_identity(
    cfg: Recipe, selections: Partition, manifest: Path, ontology: Path, base: Path, bank: Ontology
) -> str:
    config = asdict(cfg)
    config.pop("epochs")
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in (manifest, ontology, base):
        signature.update(bytes.fromhex(digest(path)))
    signature.update(bank.embeddings.numpy().tobytes())
    resources = {
        p for r in selections.adaptation for v in r.views for p in (v.radiograph, v.region)
    }
    resources.update(
        r.note_embedding for r in selections.adaptation if r.note_embedding is not None
    )
    for path in sorted(resources):
        signature.update(bytes.fromhex(digest(path)))
    return signature.hexdigest()


def fit(
    cfg: Recipe,
    manifest: Path,
    ontology: Path,
    base: Path,
    destination: Path,
    device: torch.device,
    resume: bool = False,
    writer_state: Path | None = None,
) -> TrainingSummary:
    with process_group(device) as workers:
        return fit_partition(
            cfg, manifest, ontology, base, destination, workers, resume, writer_state
        )


def fit_partition(
    cfg: Recipe,
    manifest: Path,
    ontology: Path,
    base: Path,
    destination: Path,
    workers: Workers,
    resume: bool,
    writer_state: Path | None,
) -> TrainingSummary:
    device = workers.device
    cfg.validate()
    set_seed(cfg.seed)
    bank = Ontology.load(ontology)
    if cfg.variant == "general_text" and not bank.encoder.startswith("general:"):
        raise ValueError("general text variant requires a general-domain text embedding library")
    if cfg.variant != "general_text" and bank.encoder.startswith("general:"):
        raise ValueError("biomedical text library required")
    selections = partition(read_manifest(manifest), cfg.budget)
    dataset = ProjectionSet(
        selections.adaptation, bank, cfg.image_size, cfg.vocabulary, cfg.note_limit
    )
    rng = torch.Generator().manual_seed(cfg.seed)
    batches = DataLoader(
        dataset,
        batch_sampler=EpochBatches(len(dataset), cfg.batch, workers, rng),
        collate_fn=collate_teeth,
    )
    model = DefectMapper(cfg, bank)
    model.tower.load_base(tensor_state(base))
    if writer_state is not None:
        initialize_writer(model.writer, writer_state, ontology, manifest, cfg.budget)
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.decay)
    identity = (
        training_identity(cfg, selections, manifest, ontology, base, bank) + f".{workers.size}"
    )
    if writer_state is not None:
        identity += digest(writer_state)
    scope = evaluation_scope(cfg, manifest, ontology)
    start, updates = (0, 0)
    if resume:
        start, updates = resume_epoch(destination, model, optimizer, identity, cfg.seed, rng)
        if start > cfg.epochs:
            raise ValueError("target epoch precedes saved epoch")
    elif destination.exists():
        raise FileExistsError("training output already exists")
    network = workers.wrap(model)
    last_loss = None
    for epoch in range(start, cfg.epochs):
        for source in batches:
            batch = source.on(device)
            optimizer.zero_grad(set_to_none=True)
            scores = network(batch)
            terms = objective(scores, batch, cfg, bank.sizes, model.costs)
            if not terms.total.isfinite():
                raise FloatingPointError("nonfinite training loss")
            torch.autograd.backward(terms.total)
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            last_loss = workers.mean_loss(terms.total)
        if workers.writer:
            save_epoch(
                destination, model, optimizer, epoch + 1, updates, cfg.seed, identity, rng, scope
            )
        workers.rendezvous()
    return TrainingSummary(cfg.epochs, updates, last_loss, selections.counts())
