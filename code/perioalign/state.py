from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .recipe import Recipe


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def atomic_state(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        scratch = Path(target.name)
    try:
        with scratch.open("wb") as stream:
            torch.save(dict(payload), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def evaluation_scope(cfg: Recipe, manifest: Path, ontology: Path) -> str:
    model_config = {k: v for k, v in asdict(cfg).items() if k not in ("epochs", "batch")}
    signature = hashlib.sha256(json.dumps(model_config, sort_keys=True).encode())
    for path in (manifest, ontology):
        signature.update(bytes.fromhex(digest(path)))
    return signature.hexdigest()


def random_state() -> dict[str, Any]:
    algorithm, values, pos, has_gauss, cached = np.random.get_state(legacy=True)
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "np_name": algorithm,
        "np_values": torch.tensor(np.asarray(values, dtype=np.int64)),
        "np_pos": pos,
        "np_has_gauss": has_gauss,
        "np_cached": cached,
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"].cpu())
    random.setstate(state["python"])
    np.random.set_state(
        (
            state["np_name"],
            state["np_values"].cpu().numpy().astype(np.uint32),
            state["np_pos"],
            state["np_has_gauss"],
            state["np_cached"],
        )
    )
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("resume device count differs")
        torch.cuda.set_rng_state_all(state["cuda"])


def save_epoch(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    updates: int,
    seed: int,
    identity: str,
    loader: torch.Generator,
    scope: str,
) -> None:
    atomic_state(
        path,
        {
            "format": 1,
            "evaluation_scope": scope,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "updates": updates,
            "seed": seed,
            "identity": identity,
            "random": random_state(),
            "shuffle": loader.get_state(),
        },
    )


def resume_epoch(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    identity: str,
    seed: int,
    loader: torch.Generator,
) -> tuple[int, int]:
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["format"] != 1 or state["identity"] != identity or state["seed"] != seed:
        raise ValueError("resume data, configuration or base weights differ")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_random(state["random"])
    loader.set_state(state["shuffle"])
    return int(state["epoch"]), int(state["updates"])


def tensor_state(path: Path) -> dict[str, Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(data, dict)
        or not data
        or not all(isinstance(k, str) and isinstance(v, Tensor) for k, v in data.items())
    ):
        raise ValueError("expected tensor-only state dictionary")
    return dict(data)
