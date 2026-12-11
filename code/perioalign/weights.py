from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .phenotype import TRAITS, Ontology, Trait
from .radiograph_vit import ImageTower, convert_timm_trunk
from .recipe import Recipe
from .state import atomic_state, tensor_state
from .values import keys, obj, read_object


def import_vision(cfg: Recipe, weights: Path, output: Path) -> int:
    if output.exists():
        raise FileExistsError("visual weight destination already exists")
    weights_by_name = tensor_state(weights)
    prefix = "visual.trunk."
    trunk = {k[len(prefix) :]: v for k, v in weights_by_name.items() if k.startswith(prefix)}
    converted = convert_timm_trunk(trunk or weights_by_name, cfg)
    net = ImageTower(cfg, adaptation=False)
    net.load_base(converted)
    atomic_state(output, converted)
    return sum(v.numel() for v in converted.values())


def encode_library(
    definitions: Path,
    destination: Path,
    encoder_id: str,
    encode: Callable[[Sequence[str]], Tensor],
    chunk: int,
) -> Path:
    if chunk <= 0:
        raise ValueError("text batch size must be positive")
    spec = read_object(definitions)
    keys(spec, {"traits", "contradictions"}, "prompt definitions")
    traits = obj(spec["traits"], "traits")
    keys(traits, set(TRAITS), "traits")
    ordered = [Trait.read(name, traits[name]) for name in TRAITS]
    sentences = [s for trait in ordered for s in trait.sentences]
    values = []
    for start in range(0, len(sentences), chunk):
        lines = sentences[start : start + chunk]
        block = encode(lines).detach().cpu().float()
        if block.ndim != 2 or block.shape[0] != len(lines):
            raise ValueError("text encoder did not return a vector per sentence")
        values.append(block)
    result = torch.cat(values)
    destination.mkdir(parents=True, exist_ok=False)
    filename = "attribute_vectors.npy"
    np.save(destination / filename, result.numpy(), allow_pickle=False)
    spec.update({"embeddings": filename, "text_encoder": encoder_id, "sentences": sentences})
    path = destination / "ontology.json"
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    Ontology.load(path)
    return path


def openclip_encoder(
    model: Any, tokenizer: Any, length: int, device: torch.device
) -> Callable[[Sequence[str]], Tensor]:
    model.eval().to(device)

    @torch.no_grad()
    def encode(sentences: Sequence[str]) -> Tensor:
        tokens = tokenizer(list(sentences), context_length=length).to(device)
        representation: Tensor = model.encode_text(tokens)
        return representation

    return encode
