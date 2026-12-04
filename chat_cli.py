"""Chat with your documents in the terminal.  Type /quit to exit."""
from rag.pipeline import RAGPipeline

pipe = RAGPipeline()
print(f"Answer mode: {pipe.llm.provider} {pipe.llm.model}".strip())
print(f"Index: {len(pipe.store)} chunks. Type your question, or /quit.\n")
history = []
while True:
    try:
        q = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not q:
        continue
    if q.lower() in ("/quit", "/exit"):
        break
    result = pipe.ask(q, history)
    print(f"\nBot: {result['answer']}\n")
    for s in result["sources"]:
        page = f", page {s['page']}" if s.get("page") else ""
        print(f"   [{s['n']}] {s['source']}{page} (score {s['score']:.2f})")
    print()
    history += [{"role": "user", "content": q}, {"role": "assistant", "content": result["answer"]}]
