"""Answer generation. Providers: anthropic (Claude API), ollama (local), none (no AI)."""
import requests

from . import config

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the context excerpts "
    "taken from the user's documents. Cite the excerpts you used by their numbers in square "
    "brackets, like [1] or [2][3]. If the context does not contain the answer, say you could "
    "not find it in the documents. Never invent facts. Be clear and concise."
)

DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "ollama": "llama3.2", "none": ""}


def _where(c):
    return f"{c['source']}, page {c['page']}" if c.get("page") else c["source"]


def format_context(contexts):
    return "\n\n".join(f"[{c['n']}] (source: {_where(c)})\n{c['text']}" for c in contexts)


def extractive_answer(contexts):
    lines = ["Here are the most relevant passages from your documents:\n"]
    for c in contexts:
        snippet = c["text"].strip().replace("\n", " ")
        if len(snippet) > 500:
            snippet = snippet[:500].rsplit(" ", 1)[0] + " ..."
        lines.append(f"**[{c['n']}] {_where(c)}**: {snippet}\n")
    return "\n".join(lines)


def build_messages(question, contexts, history):
    history = [m for m in (history or []) if m.get("role") in ("user", "assistant")][-6:]
    while history and history[0]["role"] != "user":
        history = history[1:]
    if history and history[-1]["role"] == "user":
        history = history[:-1]
    user = f"Context excerpts:\n\n{format_context(contexts)}\n\nQuestion: {question}"
    return [{"role": m["role"], "content": m["content"]} for m in history] + [
        {"role": "user", "content": user}]


def _ollama_running():
    try:
        return requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=0.7).ok
    except Exception:
        return False


class LLM:
    def __init__(self, provider=None, model=None):
        provider = (provider or config.LLM_PROVIDER).lower()
        if provider == "auto":
            if config.ANTHROPIC_API_KEY:
                provider = "anthropic"
            elif _ollama_running():
                provider = "ollama"
            else:
                provider = "none"
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use auto, anthropic, ollama or none.")
        self.provider = provider
        self.model = model or config.LLM_MODEL or DEFAULT_MODELS[provider]

    def generate(self, question, contexts, history=None):
        if self.provider == "none":
            return extractive_answer(contexts)
        messages = build_messages(question, contexts, history)
        if self.provider == "anthropic":
            return self._anthropic(messages)
        return self._ollama(messages)

    def _anthropic(self, messages):
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in your .env file).")
        import anthropic

        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=self.model, max_tokens=900, system=SYSTEM_PROMPT, messages=messages)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def _ollama(self, messages):
        payload = {"model": self.model, "stream": False,
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages}
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=300)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
