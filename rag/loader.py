"""Read PDF / TXT / MD / DOCX files into a list of {text, source, page} dicts."""
from pathlib import Path

from . import config


def _load_pdf(path):
    from pypdf import PdfReader

    out = []
    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            out.append({"text": text, "source": path.name, "page": i})
    if not out:
        print(f"  ! {path.name}: no text found (scanned PDF? it needs OCR)")
    return out


def _load_text(path):
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [{"text": text, "source": path.name, "page": None}] if text else []


def _load_docx(path):
    from docx import Document

    text = "\n".join(p.text for p in Document(str(path)).paragraphs).strip()
    return [{"text": text, "source": path.name, "page": None}] if text else []


def load_file(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext in (".txt", ".md"):
        return _load_text(path)
    if ext == ".docx":
        return _load_docx(path)
    return []


def load_directory(directory=None):
    directory = Path(directory or config.DOCS_DIR)
    if not directory.exists():
        raise FileNotFoundError(f"Documents folder not found: {directory}")
    pages = []
    for f in sorted(directory.iterdir()):
        if f.is_file() and f.suffix.lower() in config.SUPPORTED:
            print(f"Reading {f.name}")
            pages.extend(load_file(f))
    return pages
