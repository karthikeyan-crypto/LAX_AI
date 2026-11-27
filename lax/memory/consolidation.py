"""Idle-time memory consolidation (exclusively from Owner lines) and rule-based + LLM fact extraction."""

from __future__ import annotations

import logging
import re

from lax.brain.llm_client import LlamaServerClient
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever

DIRECT_FACT_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    ("preference", 0.85, re.compile(r"\bi (?:really )?(?:love|like|prefer|enjoy|hate|dislike) ([^.!?]{3,80})", re.I)),
    ("project", 0.90, re.compile(r"\bi(?:'m| am) (?:working on|building|coding|studying) ([^.!?]{3,80})", re.I)),
    ("personal", 0.92, re.compile(r"\bmy (?:name|favorite [a-z]+|job|goal|hobby) is ([^.!?]{2,80})", re.I)),
    ("explicit", 0.95, re.compile(r"\bremember (?:that )?([^.!?]{4,100})", re.I)),
)

FORGET_VOICE_PATTERN = re.compile(
    r"\b(?:forget that|delete that memory|forget what i just said|forget about ([^.!?]{2,60}))\b",
    re.I,
)


class MemoryConsolidator:
    """Extracts facts in real time and summarizes older Owner chat turns during idle periods."""

    def __init__(
        self,
        db: MemoryDatabase,
        retriever: MemoryRetriever,
        llm_client: LlamaServerClient,
        logger: logging.Logger,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.llm_client = llm_client
        self.logger = logger

    def check_voice_forget_command(self, user_text: str) -> str | None:
        """If the user says 'forget that' or 'forget about X', delete matching memory and return confirmation."""
        match = FORGET_VOICE_PATTERN.search(user_text)
        if not match:
            return None
        topic = (match.group(1) or "").strip()
        deleted_count = self.db.forget_matching_or_recent(topic)
        if deleted_count > 0:
            if topic:
                return f"Okay, I cleared what I had saved about {topic} from my memory."
            return "Got it—I erased that last memory from my database."
        return "I looked in my memory, but I didn't find anything matching that to delete."

    def extract_immediate_facts(self, user_text: str) -> int:
        """Fast heuristic extraction of owner preferences and ongoing projects from a single turn."""
        saved = 0
        for category, importance, pattern in DIRECT_FACT_PATTERNS:
            for match in pattern.finditer(user_text):
                fact_body = match.group(0).strip()
                emb = self.retriever.encode_for_storage(fact_body)
                mem_id = self.db.add_memory(
                    content=f"Owner said: {fact_body}",
                    category=category,
                    importance=importance,
                    embedding_blob=emb,
                )
                if mem_id > 0:
                    saved += 1
        return saved

    def run_idle_consolidation(self) -> int:
        """Summarize unconsolidated OWNER chat statements into durable facts while LAX is IDLE (ignoring LAX's own lines)."""
        rows = self.db.fetch_unconsolidated_chats(limit=24)
        if len(rows) < 6:
            return 0

        chat_ids = [r[0] for r in rows]
        # Filter strictly to role == 'user' so LAX's own affectionate/teasing lines are never saved as facts about the Owner!
        owner_statements = [f"Owner: {msg}" for _, role, msg in rows if role.lower() == "user" and len(msg.strip()) > 6]

        facts_added = 0
        if owner_statements and self.llm_client.is_healthy():
            transcript = "\n".join(owner_statements)
            prompt = [
                {
                    "role": "system",
                    "content": (
                        "Extract up to 2 durable facts about the Owner (preferences, projects, important events) "
                        "strictly from the Owner's statements below. Output one short bullet line per fact starting "
                        "with '- Owner '. If no durable facts exist, output 'NONE'."
                    ),
                },
                {"role": "user", "content": transcript},
            ]
            summary_sentences = list(self.llm_client.stream_chat_sentences(prompt, temperature=0.2, max_tokens=80))
            full_text = " ".join(summary_sentences)
            for line in full_text.splitlines():
                cleaned = line.strip().lstrip("-*").strip()
                if cleaned and cleaned.upper() != "NONE" and len(cleaned) > 10:
                    emb = self.retriever.encode_for_storage(cleaned)
                    self.db.add_memory(
                        content=cleaned,
                        category="consolidated",
                        importance=0.65,
                        embedding_blob=emb,
                    )
                    facts_added += 1

        self.db.mark_chats_consolidated(chat_ids)
        self.logger.info("Idle consolidation processed %d chat rows (%d owner facts saved).", len(chat_ids), facts_added)
        return facts_added
