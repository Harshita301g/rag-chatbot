"""A small on-disk vector store (numpy). Vectors are normalized, so dot product = cosine."""
import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, vectors=None, chunks=None, model_name=""):
        self.vectors = vectors if vectors is not None else np.zeros((0, 1), dtype="float32")
        self.chunks = chunks or []
        self.model_name = model_name

    def __len__(self):
        return len(self.chunks)

    def is_empty(self):
        return len(self.chunks) == 0

    def search(self, query_vec, k=4):
        if self.is_empty():
            return []
        scores = self.vectors @ query_vec
        top = np.argsort(-scores)[:k]
        hits = []
        for rank, i in enumerate(top, start=1):
            hit = dict(self.chunks[int(i)])
            hit["score"] = float(scores[i])
            hit["n"] = rank
            hits.append(hit)
        return hits

    def save(self, directory):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"model_name": self.model_name}), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        if not (d / "vectors.npy").exists() or not (d / "chunks.json").exists():
            return cls()
        vectors = np.load(d / "vectors.npy")
        chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        meta_file = d / "meta.json"
        name = json.loads(meta_file.read_text(encoding="utf-8")).get("model_name", "") if meta_file.exists() else ""
        return cls(vectors, chunks, name)
