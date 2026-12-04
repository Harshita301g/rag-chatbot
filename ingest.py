"""Build the search index from everything in the documents/ folder.

Usage:  python ingest.py
        python ingest.py --docs_dir "C:\\path\\to\\my\\files"
"""
import argparse

from rag.pipeline import RAGPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--docs_dir", default=None, help="folder with PDF/TXT/MD/DOCX files (default: documents/)")
args = ap.parse_args()

stats = RAGPipeline().ingest(args.docs_dir)
print(f"Indexed {stats['chunks']} chunks from {stats['files']} file(s). Index saved to index/")
