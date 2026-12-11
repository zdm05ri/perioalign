from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler


@dataclass(frozen=True)
class Workers:
    rank: int
    size: int
    device: torch.device

    @property
    def writer(self) -> bool:
        return self.rank == 0

    def wrap(self, module: nn.Module) -> nn.Module:
        if self.size == 1:
            return module
        ids = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(module, device_ids=ids, broadcast_buffers=False)

    def rendezvous(self) -> None:
        if self.size > 1:
            dist.barrier()

    def mean_loss(self, value: Tensor) -> float:
        sample = value.detach().clone()
        if self.size > 1:
            dist.all_reduce(sample)
        return float(sample) / self.size


@contextmanager
def process_group(device: torch.device) -> Iterator[Workers]:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size < 1:
        raise ValueError("invalid world size")
    if size == 1:
        yield Workers(0, 1, device)
        return
    if device.type not in ("cpu", "cuda"):
        raise ValueError("distributed adaptation requires CPU or CUDA")
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    if not 0 <= rank < size:
        raise ValueError("invalid process rank")
    if device.type == "cuda":
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    existing = dist.is_initialized()
    if existing:
        if dist.get_world_size() != size or dist.get_rank() != rank:
            raise ValueError("existing process group differs from launch configuration")
    else:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        yield Workers(rank, size, device)
    finally:
        if not existing:
            dist.destroy_process_group()


def distribute_order(
    order: Sequence[int], local_batch: int, rank: int, size: int
) -> list[list[int]]:
    if size < 1 or not 0 <= rank < size or local_batch < 1:
        raise ValueError("invalid sharding dimensions")
    if len(order) < size:
        raise ValueError("fewer adaptation teeth than workers")
    stride = local_batch * size
    chunks = [list(order[i : i + stride]) for i in range(0, len(order), stride)]
    if len(chunks) > 1 and len(chunks[-1]) < size:
        tail = chunks.pop()
        chunks[-1].extend(tail)
    return [chunk[rank::size] for chunk in chunks]


class EpochBatches(Sampler[list[int]]):
    def __init__(
        self, teeth: int, batch: int, workers: Workers, generator: torch.Generator
    ) -> None:
        self.teeth = teeth
        self.batch = batch
        self.workers = workers
        self.generator = generator

    def __iter__(self) -> Iterator[list[int]]:
        order = torch.randperm(self.teeth, generator=self.generator).tolist()
        return iter(distribute_order(order, self.batch, self.workers.rank, self.workers.size))

    def __len__(self) -> int:
        return len(
            distribute_order(range(self.teeth), self.batch, self.workers.rank, self.workers.size)
        )
