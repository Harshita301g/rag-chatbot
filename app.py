"""Streamlit chat UI.  Run:  streamlit run app.py"""
import streamlit as st

from rag import config
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="Chat with your documents", page_icon="📚")


@st.cache_resource(show_spinner="Starting up...")
def get_pipeline():
    return RAGPipeline()


pipe = get_pipeline()
config.DOCS_DIR.mkdir(exist_ok=True)

# ---------- sidebar ----------
with st.sidebar:
    st.header("Your documents")
    mode = f"{pipe.llm.provider} {pipe.llm.model}".strip()
    st.caption(f"Answer mode: **{mode}**")
    if pipe.llm.provider == "none":
        st.info("No AI model configured, so answers are the best-matching passages. "
                "Add an API key or install Ollama (see README) for written answers.")

    uploaded = st.file_uploader(
        "Add files", type=["pdf", "txt", "md", "docx"], accept_multiple_files=True)
    if st.button("Build / rebuild index", type="primary", use_container_width=True):
        for f in uploaded or []:
            (config.DOCS_DIR / f.name).write_bytes(f.getbuffer())
        try:
            with st.spinner("Reading and indexing documents (first run downloads the embedding model)..."):
                stats = pipe.ingest()
            st.success(f"Indexed {stats['chunks']} chunks from {stats['files']} file(s).")
        except Exception as e:
            st.error(str(e))

    files = sorted(p.name for p in config.DOCS_DIR.iterdir()
                   if p.suffix.lower() in config.SUPPORTED)
    st.write(f"**{len(files)} file(s) in documents/**" if files else "No files yet.")
    for name in files:
        st.caption(f"• {name}")
    st.caption(f"Index: {len(pipe.store)} chunks")

    top_k = st.slider("Passages to retrieve", 1, 8, config.TOP_K)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            page = f", page {s['page']}" if s.get("page") else ""
            st.markdown(f"**[{s['n']}] {s['source']}{page}**  ·  relevance {s['score']:.2f}")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


# ---------- chat ----------
st.title("📚 Chat with your documents")
st.caption("Answers come only from the files you indexed, with sources shown.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

if question := st.chat_input("Ask a question about your documents"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                result = pipe.ask(question, history, top_k)
        except Exception as e:
            result = {"answer": f"Error: {e}", "sources": []}
        st.markdown(result["answer"])
        show_sources(result["sources"])
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]})
