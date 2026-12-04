"""Split long text into overlapping chunks, preferring paragraph/sentence ends."""
import re


def chunk_text(text, size=800, overlap=150):
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "),
                      window.rfind("? "), window.rfind("! "))
            if cut > size * 0.5:  # only snap if it doesn't make the chunk tiny
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks
