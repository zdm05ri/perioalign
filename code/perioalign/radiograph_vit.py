from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .recipe import Recipe


class ResidualProjection(nn.Module):
    def __init__(self, width: int, output: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = nn.Linear(width, output)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, output, bias=False)
        self.factor = alpha / rank
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: Tensor) -> Tensor:
        result: Tensor = self.base(inputs) + self.up(self.down(inputs)) * self.factor
        return result


class PatchAttention(nn.Module):
    def __init__(self, cfg: Recipe, adapt: bool) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.qkv: nn.Module
        if adapt:
            self.qkv = ResidualProjection(cfg.width, 3 * cfg.width, cfg.rank, cfg.alpha)
        else:
            self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.output = nn.Linear(cfg.width, cfg.width)

    def forward(self, tokens: Tensor) -> Tensor:
        b, n, d = tokens.shape
        packed = self.qkv(tokens).reshape(b, n, 3, self.heads, d // self.heads)
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(query, key, value)
        result: Tensor = self.output(mixed.transpose(1, 2).reshape(b, n, d))
        return result


class ImageBlock(nn.Module):
    def __init__(self, cfg: Recipe, adapt: bool) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(cfg.width, eps=1e-6)
        self.attention = PatchAttention(cfg, adapt)
        self.ff_norm = nn.LayerNorm(cfg.width, eps=1e-6)
        hidden = cfg.width * cfg.expansion
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, hidden), nn.GELU(), nn.Linear(hidden, cfg.width)
        )

    def forward(self, tokens: Tensor) -> Tensor:
        attended = tokens + self.attention(self.attn_norm(tokens))
        result: Tensor = attended + self.mlp(self.ff_norm(attended))
        return result


class ImageTower(nn.Module):
    def __init__(self, cfg: Recipe, adaptation: bool) -> None:
        super().__init__()
        self.patch = cfg.patch
        self.side = cfg.image_size // cfg.patch
        self.stem = nn.Conv2d(3, cfg.width, cfg.patch, stride=cfg.patch)
        self.prefix = nn.Parameter(torch.empty(1, 1, cfg.width))
        self.position = nn.Parameter(torch.empty(1, self.side**2 + 1, cfg.width))
        self.blocks = nn.ModuleList(
            [
                ImageBlock(cfg, adaptation and cfg.variant != "no_lora" and i >= cfg.blocks - 4)
                for i in range(cfg.blocks)
            ]
        )
        self.norm = nn.LayerNorm(cfg.width, eps=1e-6)
        nn.init.trunc_normal_(self.prefix, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        if adaptation:
            self.requires_grad_(False)
            for layer in self.modules():
                if isinstance(layer, ResidualProjection):
                    layer.down.requires_grad_(True)
                    layer.up.requires_grad_(True)

    def patch_tokens(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("expected grayscale image batch")
        if images.shape[2:] != (self.patch * self.side, self.patch * self.side):
            raise ValueError("input does not match the position grid")
        pixels = images.expand(-1, 3, -1, -1)
        result: Tensor = self.stem(pixels).flatten(2).transpose(1, 2) + self.position[:, 1:]
        return result

    def encode(self, patches: Tensor) -> Tensor:
        prefix = (self.prefix + self.position[:, :1]).expand(patches.shape[0], -1, -1)
        tokens = torch.cat((prefix, patches), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        result: Tensor = self.norm(tokens)
        return result

    def forward(self, images: Tensor) -> Tensor:
        return self.encode(self.patch_tokens(images))

    def load_base(self, state: dict[str, Tensor]) -> None:
        own = self.state_dict()
        required = {}
        consumed = set()
        for name, default in own.items():
            if ".qkv.up." in name or ".qkv.down." in name:
                required[name] = default
                continue
            original = name.replace(".qkv.base.", ".qkv.")
            if original not in state:
                raise ValueError(f"base visual weights missing {original}")
            required[name] = state[original]
            consumed.add(original)
        if consumed != set(state):
            raise ValueError("unexpected base visual weights")
        self.load_state_dict(required)


def convert_timm_trunk(state: dict[str, Tensor], cfg: Recipe) -> dict[str, Tensor]:
    names = {
        "cls_token": "prefix",
        "pos_embed": "position",
        "patch_embed.proj.weight": "stem.weight",
        "patch_embed.proj.bias": "stem.bias",
        "norm.weight": "norm.weight",
        "norm.bias": "norm.bias",
    }
    modules = {
        "norm1": "attn_norm",
        "attn.qkv": "attention.qkv",
        "attn.proj": "attention.output",
        "norm2": "ff_norm",
        "mlp.fc1": "mlp.0",
        "mlp.fc2": "mlp.2",
    }
    for i in range(cfg.blocks):
        for original, internal in modules.items():
            for field in ("weight", "bias"):
                names[f"blocks.{i}.{original}.{field}"] = f"blocks.{i}.{internal}.{field}"
    result = {}
    for old, new in names.items():
        if old not in state:
            raise ValueError(f"unsupported visual trunk: missing {old}")
        result[new] = state[old]
    extras = set(state) - set(names)
    if extras:
        raise ValueError(f"unsupported visual trunk parameters: {sorted(extras)[:3]}")
    return result
