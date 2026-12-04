"""Turns text into vectors with a local sentence-transformers model (no API key)."""
import os

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Embedder:
    def __init__(self, model_name):
        self.model_name = model_name
        self._model = None  # loaded on first use so the app starts fast

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            print(f"Loading embedding model {self.model_name} (first run downloads ~90 MB)...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts, batch_size=32):
        vecs = self._load().encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")
