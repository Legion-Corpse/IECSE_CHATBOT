"""The chatbot. One conversation with every feature:
document-return, question answering, multimodal, and persistent memory.

    python scripts/chat.py                 # interactive
    python scripts/chat.py "your question"  # one-shot

Run `python scripts/ingest.py samples/` first to populate the index.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag
from rag import config
from rag.memory import JsonMemoryStore, update_rolling_summary


def respond(store, conv_id, query):
    recent = store.get_recent(conv_id, config.MEMORY_WINDOW)
    summary = store.get_summary(conv_id)
    r = rag.answer(query, history=recent, summary=summary)
    store.add_message(conv_id, "user", query)
    store.add_message(conv_id, "assistant", r["answer"])
    update_rolling_summary(conv_id, query, r["answer"], store)
    return r


def show(r):
    print(f"\nBot: {r['answer']}")
    if r.get("citations"):
        print("   source:", ", ".join(f"{c['title']} p.{c['page']}" for c in r["citations"]))
    if r.get("images"):
        print("   images:", ", ".join(Path(p).name for p in r["images"]))
    print()


def main():
    store = JsonMemoryStore()
    conv = store.create_conversation("local", "chat")

    if len(sys.argv) > 1:
        show(respond(store, conv, " ".join(sys.argv[1:])))
        return

    print("CS&E department chatbot. Ask a question, or request a document "
          "(e.g. 'give me the attendance form'). Type exit to quit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if q:
            show(respond(store, conv, q))


if __name__ == "__main__":
    main()
