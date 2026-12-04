"""Offline tests: no internet, no API key, no model download.  Run: python tests/test_pipeline.py"""
import re
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config
from rag.chunker import chunk_text
from rag.loader import load_file
from rag.pipeline import RAGPipeline
from rag.store import VectorStore

STOP = {"the", "a", "of", "to", "and", "is", "are", "in", "for", "per", "do", "does", "how", "many", "what"}


class FakeEmbedder:
    """Bag-of-words hashing 'embeddings' so tests run without a real model."""
    model_name = "fake"

    def encode(self, texts):
        out = np.zeros((len(texts), 512), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                if w not in STOP:
                    out[i, zlib.crc32(w.encode()) % 512] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


class FakeLLM:
    provider, model = "fake", "fake"

    def generate(self, question, contexts, history=None):
        return "ANSWER from " + contexts[0]["source"]


def test_chunker():
    text = ("This is a sentence. " * 200).strip()
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 5 and all(len(c) <= 300 for c in chunks)
    assert chunk_text("short", 300, 50) == ["short"]
    assert chunk_text("   ", 300, 50) == []


def test_loader_and_docx(tmp):
    (tmp / "a.txt").write_text("hello world", encoding="utf-8")
    assert load_file(tmp / "a.txt")[0]["source"] == "a.txt"
    from docx import Document
    d = Document()
    d.add_paragraph("docx paragraph text")
    d.save(tmp / "b.docx")
    assert "docx paragraph" in load_file(tmp / "b.docx")[0]["text"]


def test_pipeline(tmp):
    docs, index = tmp / "docs", tmp / "index"
    docs.mkdir()
    for f in config.DOCS_DIR.glob("sample_*"):
        (docs / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

    pipe = RAGPipeline(embedder=FakeEmbedder(), llm=FakeLLM(), store=VectorStore(), min_score=0.1)
    stats = pipe.ingest(docs, index)
    assert stats["files"] == 2 and stats["chunks"] >= 2

    r = pipe.ask("How many vacation days do employees get?")
    assert r["sources"][0]["source"] == "sample_company_handbook.md", r["sources"][0]
    assert r["answer"].startswith("ANSWER")

    r = pipe.ask("What should I do if my laptop is stolen? security hotline")
    assert r["sources"][0]["source"] == "sample_it_security.txt", r["sources"][0]

    r = pipe.ask("quantum chromodynamics gluon")
    assert r["sources"] == [] and "couldn't find" in r["answer"]

    reloaded = VectorStore.load(index)  # persistence round-trip
    assert len(reloaded) == stats["chunks"] and reloaded.model_name == "fake"

    empty = RAGPipeline(embedder=FakeEmbedder(), llm=FakeLLM(), store=VectorStore())
    assert "No documents" in empty.ask("anything")["answer"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        test_chunker()
        test_loader_and_docx(t)
        test_pipeline(t)
    print("All tests passed.")
