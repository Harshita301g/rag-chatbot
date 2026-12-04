# Chat with Your Documents (RAG Chatbot)

Upload PDFs, Word files, text or Markdown notes, then ask questions in plain English.
The bot finds the most relevant passages and answers **only from your documents**,
showing the sources it used.

## How it works

    documents/  ->  loader  ->  chunker  ->  embeddings  ->  vector index (index/)
                                                                   |
    your question -> embed -> find top matching chunks -> LLM writes answer + citations

| Piece | File | Tool |
|---|---|---|
| Read PDF/DOCX/TXT/MD | `rag/loader.py` | pypdf, python-docx |
| Split into chunks | `rag/chunker.py` | 800 characters, 150 overlap, snaps to sentence ends |
| Embeddings (local, free) | `rag/embedder.py` | sentence-transformers `all-MiniLM-L6-v2` |
| Vector store | `rag/store.py` | numpy, cosine similarity, saved to `index/` |
| Answer generation | `rag/llm.py` | Claude API, Ollama (local), or no-AI mode |
| Pipeline | `rag/pipeline.py` | ingest + ask, with a relevance cutoff |
| UI | `app.py` | Streamlit chat |

If nothing in your documents matches the question well enough, the bot says so
instead of guessing. That is the main protection against made-up answers.

## Setup in VS Code (Windows)

1. Install Python 3.10 or newer and VS Code with the Python extension.
2. Extract the zip, then **File > Open Folder** and pick the folder that contains `app.py`.
3. Open the terminal (Ctrl+`) and run:

       python -m venv .venv
       .venv\Scripts\activate
       python -m pip install --upgrade pip
       pip install -r requirements.txt

   The install is large (PyTorch comes with sentence-transformers) and takes several minutes.
4. Ctrl+Shift+P > **Python: Select Interpreter** > choose `.venv`.

Mac/Linux: activate with `source .venv/bin/activate`.

## Choose how answers are written

Copy `.env.example` to `.env` and edit it. Pick one:

- **No setup (default):** the bot shows the best-matching passages from your files.
  It works, but answers are not written in sentences.
- **Claude API:** set `ANTHROPIC_API_KEY=...` (get a key at https://console.anthropic.com).
  Uses `claude-haiku-5-5` unless you set `LLM_MODEL`.
- **Ollama (free, local):** install https://ollama.com, run `ollama pull llama3.2`, keep
  Ollama running. `LLM_PROVIDER=auto` detects it.

The sidebar of the app shows which mode is active.

## Run it

Put your files in `documents/` (two sample files are included), then:

    python ingest.py          # builds the index (first run downloads a ~90 MB model)
    streamlit run app.py      # opens http://localhost:8501

You can also upload files and click **Build / rebuild index** inside the app.
VS Code users can press F5 and choose a configuration: Build index, Chat in terminal,
Web app, or Run tests.

Terminal chat without the browser: `python chat_cli.py`

Try these with the sample files:
- How many vacation days do employees get?
- What happens to unused vacation days?
- What should I do if my laptop is stolen?
- What is the meal allowance when travelling?

## Tests

    python tests/test_pipeline.py

These run offline with fake embeddings and a fake LLM, so they need no internet or key.

## Settings (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | auto | auto, anthropic, ollama, none |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 150 | chunk length and overlap in characters |
| `TOP_K` | 4 | passages sent to the model |
| `MIN_SCORE` | 0.25 | below this similarity, the bot says it found nothing |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | any sentence-transformers model (rebuild the index after changing) |

If answers say "couldn't find anything" for questions you know are covered, lower `MIN_SCORE`
to about 0.15. If the bot answers from unrelated text, raise it.

## Troubleshooting

- **`No module named ...`**: the venv isn't active. Run `.venv\Scripts\activate` first.
- **"No text found" for a PDF**: it is probably a scan (images). Run OCR on it first.
- **Changed the embedding model**: click Build / rebuild index again.
- **Streamlit prints a torch "classes" warning in the terminal**: harmless.
- **Model download fails**: the first run needs internet to fetch the embedding model.
  After that it works offline (except Claude API mode).

## Ideas to extend

- Swap the numpy store for ChromaDB or FAISS (only `rag/store.py` changes).
- Add a re-ranker, or hybrid keyword + vector search.
- Add OCR for scanned PDFs, or load web pages.
- Deploy on Hugging Face Spaces or Streamlit Community Cloud.
