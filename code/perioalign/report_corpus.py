from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .accrual import partition, read_manifest
from .mapping import NoteWriter
from .objectives import token_loss
from .phenotype import Ontology
from .recipe import Recipe
from .state import atomic_state, digest, set_seed
from .values import integer, keys, local_path, obj, sequence, string


@dataclass(frozen=True)
class Report:
    record: str
    patient: str
    representation: Path
    tokens: tuple[int, ...]


class EmbeddedReports(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, path: Path, bank: Ontology, cfg: Recipe, excluded: set[str]) -> None:
        self.rows = []
        self.dimension = bank.embeddings.shape[1]
        seen = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                data = obj(json.loads(line), "unpaired report")
                keys(
                    data,
                    {"record", "patient", "representation", "tokens", "text_encoder"},
                    "unpaired report",
                )
                patient = string(data["patient"], "patient key")
                record = string(data["record"], "report key")
                if record in seen:
                    raise ValueError("unpaired report included twice")
                seen.add(record)
                if patient in excluded:
                    raise ValueError("unpaired reports overlap reserved patients")
                if data["text_encoder"] != bank.encoder:
                    raise ValueError("report and attribute embedding spaces differ")
                ids = tuple(
                    integer(t, "token", 1) for t in sequence(data["tokens"], "report tokens")
                )
                if not 2 <= len(ids) <= cfg.note_limit or max(ids) >= cfg.vocabulary:
                    raise ValueError("unpaired note outside configured token limits")
                self.rows.append(
                    Report(record, patient, local_path(path.parent, data["representation"]), ids)
                )
        if not self.rows:
            raise ValueError("empty report corpus")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        row = self.rows[index]
        representation = torch.as_tensor(
            np.load(row.representation, allow_pickle=False), dtype=torch.float32
        )
        if (
            representation.shape != (self.dimension,)
            or not representation.isfinite().all()
            or representation.norm() == 0
        ):
            raise ValueError("invalid unpaired report representation")
        return representation, torch.tensor(row.tokens, dtype=torch.long)


def collate_reports(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    features, notes = zip(*batch, strict=True)
    return torch.stack(features), pad_sequence(list(notes), batch_first=True, padding_value=0)


def fit_writer(
    cfg: Recipe, corpus: Path, manifest: Path, ontology: Path, output: Path, device: torch.device
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("description state already exists")
    if cfg.variant == "no_description":
        raise ValueError("description training requires a writer")
    set_seed(cfg.seed)
    bank = Ontology.load(ontology)
    design = partition(read_manifest(manifest), cfg.budget)
    excluded = {r.patient for r in (*design.held_out, *design.transport)}
    dataset = EmbeddedReports(corpus, bank, cfg, excluded)
    loader = DataLoader(dataset, batch_size=cfg.batch, shuffle=True, collate_fn=collate_reports)
    writer = NoteWriter(bank.embeddings.shape[1], cfg).to(device)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    tokens_seen = 0
    weighted_loss = 0.0
    steps = 0
    for _ in range(cfg.epochs):
        for features, tokens in loader:
            inputs = features.to(device)
            target = tokens.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = writer(inputs, target[:, :-1])
            loss = token_loss(scores, target, inputs)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(
                writer.parameters(), cfg.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            count = int((target[:, 1:] != 0).sum())
            tokens_seen += count
            weighted_loss += float(loss.detach()) * count
            steps += 1
    atomic_state(
        output,
        {
            "writer": writer.state_dict(),
            "ontology": digest(ontology),
            "manifest": digest(manifest),
            "budget": cfg.budget,
            "seed": cfg.seed,
            "updates": steps,
            "corpus": digest(corpus),
        },
    )
    return {
        "reports": len(dataset),
        "updates": steps,
        "tokens_seen": tokens_seen,
        "mean_training_nll": weighted_loss / tokens_seen,
    }


def initialize_writer(
    writer: NoteWriter | None, source: Path, ontology: Path, manifest: Path, budget: int
) -> None:
    if writer is None:
        raise ValueError("cannot load a removed description head")
    saved = torch.load(source, weights_only=True, map_location="cpu")
    if (saved["ontology"], saved["manifest"], saved["budget"]) != (
        digest(ontology),
        digest(manifest),
        budget,
    ):
        raise ValueError("description pretraining scope differs from adaptation")
    writer.load_state_dict(saved["writer"])
