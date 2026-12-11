from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from torch import Tensor

from .accrual import Tooth
from .values import integer, keys, obj, string


def save_numpy(path: Path, value: np.ndarray[Any, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as out:
            np.save(out, value, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class NoteLinker:
    def __init__(
        self,
        embeddings: Callable[[Sequence[str]], Tensor],
        tokenize: Callable[[Sequence[str]], Tensor],
        vocabulary: int,
        limit: int,
        batch: int,
    ) -> None:
        self.encode = embeddings
        self.tokenize = tokenize
        self.vocabulary = integer(vocabulary, "vocabulary", 3)
        self.limit = integer(limit, "limit", 2)
        self.batch = integer(batch, "batch", 1)

    def batch_vectors(self, texts: list[str]) -> tuple[np.ndarray[Any, Any], list[list[int]]]:
        vectors = self.encode(texts).detach().float().cpu().numpy()
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError("note encoder returned invalid embeddings")
        if (np.linalg.norm(vectors, axis=1) == 0).any():
            raise ValueError("empty note embedding")
        tokens = self.tokenize(texts).detach().cpu().numpy()
        if (
            tokens.ndim != 2
            or len(tokens) != len(texts)
            or not np.issubdtype(tokens.dtype, np.integer)
        ):
            raise ValueError("invalid note vocabulary output")
        ids = []
        for row in tokens:
            nonzero = np.flatnonzero(row)
            if len(nonzero) < 2 or len(nonzero) > self.limit:
                raise ValueError("note token count outside configured limits")
            if not np.array_equal(nonzero, np.arange(len(nonzero))):
                raise ValueError("note padding must follow the end token")
            sentence = row[: len(nonzero)]
            if (sentence < 1).any() or (sentence >= self.vocabulary).any():
                raise ValueError("token not in decoder vocabulary")
            ids.append(list(map(int, sentence)))
        return vectors, ids

    def link(self, source: Path, output: Path, vector_directory: str) -> dict[str, int]:
        if output.parent.resolve() != source.parent.resolve():
            raise ValueError("linked manifest must share the source directory")
        if output.exists():
            raise FileExistsError("linked manifest already exists")
        if Path(vector_directory).name != vector_directory or vector_directory in (".", "..", ""):
            raise ValueError("vector directory must be one relative component")
        folder = source.parent / vector_directory
        folder.mkdir(exist_ok=False)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
            temporary = Path(file.name)
        counts = {"teeth": 0, "encoded_notes": 0, "missing_notes": 0}
        created = []
        try:
            with (
                source.open(encoding="utf-8") as lines,
                temporary.open("w", encoding="utf-8") as target,
            ):
                while True:
                    batch = []
                    for _ in range(self.batch):
                        line = lines.readline()
                        if not line:
                            break
                        row = obj(json.loads(line), "note source")
                        keys(row, {"record", "note"}, "note source")
                        raw = obj(row["record"], "tooth record")
                        if "note_embedding" in raw or "note_tokens" in raw:
                            raise ValueError("input record already contains linked text")
                        raw.update({"note_embedding": None, "note_tokens": []})
                        Tooth.read(raw, source.parent)
                        note = string(row["note"], "note") if row["note"] is not None else None
                        batch.append((raw, note))
                    if not batch:
                        break
                    texts = [text for _, text in batch if text is not None]
                    if texts:
                        vectors, tokens = self.batch_vectors(texts)
                    at = 0
                    for raw, note in batch:
                        if note is not None:
                            name = f"sentence_{counts['encoded_notes']:08d}.npy"
                            dest = folder / name
                            save_numpy(dest, vectors[at])
                            created.append(dest)
                            raw["note_tokens"] = tokens[at]
                            raw["note_embedding"] = str(Path(vector_directory) / name)
                            at += 1
                            counts["encoded_notes"] += 1
                        else:
                            counts["missing_notes"] += 1
                        target.write(json.dumps(raw, allow_nan=False) + "\n")
                        counts["teeth"] += 1
                if not counts["teeth"]:
                    raise ValueError("empty note source")
            os.replace(temporary, output)
        except BaseException:
            for entry in created:
                entry.unlink(missing_ok=True)
            folder.rmdir()
            raise
        finally:
            temporary.unlink(missing_ok=True)
        return counts
