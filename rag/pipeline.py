"""Ties it together: ingest documents -> retrieve relevant chunks -> generate an answer."""
from . import config
from .chunker import chunk_text
from .embedder import Embedder
from .llm import LLM, extractive_answer
from .loader import load_directory
from .store import VectorStore


class RAGPipeline:
    def __init__(self, embedder=None, llm=None, store=None, min_score=None):
        self.embedder = embedder if embedder is not None else Embedder(config.EMBEDDING_MODEL)
        self.llm = llm if llm is not None else LLM()
        self.store = store if store is not None else VectorStore.load(config.INDEX_DIR)
        self.min_score = config.MIN_SCORE if min_score is None else min_score

    def ingest(self, docs_dir=None, index_dir=None):
        """Read every document, split into chunks, embed, and save the index."""
        pages = load_directory(docs_dir)
        chunks = []
        for p in pages:
            for piece in chunk_text(p["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                chunks.append({"text": piece, "source": p["source"], "page": p["page"]})
        if not chunks:
            raise ValueError("No readable text found. Add PDF, TXT, MD or DOCX files to the documents folder.")
        vectors = self.embedder.encode([c["text"] for c in chunks])
        self.store = VectorStore(vectors, chunks, self.embedder.model_name)
        self.store.save(index_dir or config.INDEX_DIR)
        return {"files": len({c["source"] for c in chunks}), "chunks": len(chunks)}

    def ask(self, question, history=None, top_k=None):
        question = question.strip()
        if self.store.is_empty():
            return {"answer": "No documents are indexed yet. Add files to the documents folder "
                              "and build the index (button in the app, or `python ingest.py`).",
                    "sources": []}
        if self.store.model_name and self.store.model_name != self.embedder.model_name:
            raise RuntimeError("The index was built with a different embedding model. Rebuild the index.")
        q_vec = self.embedder.encode([question])[0]
        hits = [h for h in self.store.search(q_vec, top_k or config.TOP_K)
                if h["score"] >= self.min_score]
        if not hits:
            return {"answer": "I couldn't find anything relevant to that in your documents.",
                    "sources": []}
        for i, h in enumerate(hits, start=1):
            h["n"] = i
        try:
            answer = self.llm.generate(question, hits, history)
        except Exception as e:  # network/key problems: still show something useful
            answer = f"_(The language model call failed: {e})_\n\n" + extractive_answer(hits)
        return {"answer": answer, "sources": hits}
