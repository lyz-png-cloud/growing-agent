"""Run `python -B demo.py` to see a correction survive a database restart.

All dialogue is synthetic. The retriever supplies the reply directly, so this
example needs only Python's standard library and the local project modules.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from conversation_store import ConversationStore
from memory_retrieval import MemoryRetriever
from memory_store import MemoryStore


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(db: Path) -> None:
    question = "Where does the astronomy club meet?"
    with ConversationStore(db) as chat, MemoryStore(db) as memory:
        session = chat.create_conversation()
        chat.save_turn(session, "What is 6 times 7?", "42.")
        unrelated = chat.load_messages(session)

        original = memory.add_manual("The astronomy club meets in the library.")
        hits = MemoryRetriever(memory).retrieve(question)
        check([m["id"] for m in hits] == [original["id"]], "Expected one club memory.")
        reply = hits[0]["content"]

        # Save the link to the memory in the same transaction as the reply.
        def record_source(connection):
            memory.record_context_usage([hits[0]["id"]], session, connection)

        chat.save_turn(session, question, reply, on_saved=record_source)
        raw = chat.load_messages(session)
        check(len(raw) == 4 and memory.load_safe_chat_messages(session) == raw,
              "Expected both turns to appear before correction.")
        print(question)
        print("Before correction:", reply)

        new_fact = "The astronomy club meets in the observatory."
        replacement = memory.correct_memory(original["id"], new_fact)

    # Reopen both stores to check what a later session can actually retrieve.
    with ConversationStore(db) as chat, MemoryStore(db) as memory:
        retriever = MemoryRetriever(memory)
        hits = retriever.retrieve(question)
        check([(m["id"], m["content"]) for m in hits] == [(replacement["id"], new_fact)],
              "Only the corrected memory should be retrieved.")
        print("After reopening:  ", hits[0]["content"])

        check(chat.load_messages(session) == raw, "The original transcript changed.")
        check(memory.load_safe_chat_messages(session) == unrelated,
              "Only the unrelated math exchange should remain in context.")
        print("History: both turns preserved. Chat context: only the math turn remains.")

        # Forgetting excludes the memory from retrieval without purging the database.
        check(memory.forget_memory(replacement["id"]), "Could not forget the memory.")
        check(not retriever.retrieve(question), "A forgotten or outdated answer resurfaced.")
        print("After forgetting: no matching memories.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="growing-agent-") as folder:
        run(Path(folder) / "demo.db")
