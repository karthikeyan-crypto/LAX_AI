"""Idle-time memory consolidation (exclusively from Owner lines) and rule-based + LLM fact extraction."""

from __future__ import annotations

import logging
import re

from lax.brain.llm_client import LlamaServerClient
from lax.brain.persona import is_distress_message
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever

DIRECT_FACT_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    ("preference", 0.85, re.compile(r"\bi (?:really )?(?:love|like|prefer|enjoy|hate|dislike) ([^.!?]{3,80})", re.I)),
    ("project", 0.90, re.compile(r"\bi(?:'m| am) (?:working on|building|coding|studying) ([^.!?]{3,80})", re.I)),
    ("personal", 0.92, re.compile(r"\bmy (?:name|favorite [a-z]+|job|goal|hobby) is ([^.!?]{2,80})", re.I)),
    ("explicit", 0.95, re.compile(r"^\s*(?:(?:lax|hey lax|please)\s*,?\s*)?remember (?:that )?([^.!?]{4,100})", re.I)),
)

# Anchored imperative forget pattern: requires explicit start-of-command ("forget that", "forget about <topic>")
# and never triggers on "don't forget that..." or "forget about it".
FORGET_VOICE_PATTERN = re.compile(
    r"^\s*(?:(?:lax|hey lax|please)\s*,?\s*)?(?:forget that|delete that memory|forget what i just said|forget about ([a-zA-Z0-9 _\-]{2,60}))\s*[.!]?\s*$",
    re.I,
)

# Statements targeting LAX or expressing self-deprecation/conversational filler must not be saved as preference facts
NON_FACT_TARGET_RE = re.compile(
    r"^(?:you|you\s+so\s+much|you\s+too|myself|my\s+life|being\s+here|it|that|this|when\s+you\b|how\s+you\b)$",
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
        self.min_rows: int = int(self.db.config.get("memory", "consolidation_min_rows", 6))

    def check_voice_forget_command(self, user_text: str) -> str | None:
        """If the user gives an explicit 'forget that' or 'forget about X' command, delete matching memory."""
        cleaned = user_text.strip()
        match = FORGET_VOICE_PATTERN.match(cleaned)
        if not match:
            return None
        topic = (match.group(1) or "").strip()
        if topic.lower() in ("it", "that", "this", "everything"):
            if topic.lower() == "it":
                return None
            topic = ""
        deleted_count = self.db.forget_matching_or_recent(topic)
        if deleted_count > 0:
            if topic:
                return f"Okay, I cleared what I had saved about {topic} from my memory."
            return "Got it—I erased that last memory from my database."
        return "I looked in my memory, but I didn't find anything matching that to delete."

    def extract_immediate_facts(self, user_text: str) -> int:
        """Fast heuristic extraction of owner preferences and ongoing projects from a single non-distress turn."""
        cleaned = user_text.strip()
        if not cleaned or is_distress_message(cleaned, self.retriever.embedder.max_cosine_similarity):
            return 0
        if "don't forget" in cleaned.lower() or "do not forget" in cleaned.lower():
            return 0

        saved = 0
        for category, importance, pattern in DIRECT_FACT_PATTERNS:
            for match in pattern.finditer(cleaned):
                target_obj = (match.group(1) or "").strip()
                if NON_FACT_TARGET_RE.match(target_obj):
                    continue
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
        if len(rows) < self.min_rows:
            return 0

        # Do not mark chats consolidated when llama-server is offline
        if not self.llm_client.is_healthy():
            return 0

        chat_ids = [r[0] for r in rows]
        # Filter strictly to role == 'user' and non-distress lines so LAX's own replies or crisis turns are never saved
        owner_statements = [
            f"Owner: {msg}"
            for _, role, msg in rows
            if role.lower() == "user" and len(msg.strip()) > 6 and not is_distress_message(msg)
        ]

        if not owner_statements:
            self.db.mark_chats_consolidated(chat_ids)
            return 0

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

        # If llama-server failed mid-request and yielded its connection error fallback, abort without marking consolidated
        if "trouble connecting to my local language server" in full_text.lower():
            return 0

        facts_added = 0
        for line in full_text.splitlines():
            cleaned = line.strip().lstrip("-*").strip()
            if (
                cleaned
                and cleaned.upper() != "NONE"
                and len(cleaned) > 10
                and "trouble connecting" not in cleaned.lower()
            ):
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
