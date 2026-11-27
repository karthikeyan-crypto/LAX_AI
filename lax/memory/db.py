"""SQLite3 database manager with FTS5 search, clean connection closing, and voice/GUI memory correction ('forget that')."""

from __future__ import annotations

import contextlib
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from lax.core.config import LaxConfig


@dataclass(frozen=True)
class MemoryRecord:
    """Single long-term memory entry retrieved from SQLite."""

    id: int
    category: str
    content: str
    importance: float
    created_at: float
    last_accessed_at: float
    access_count: int
    embedding_blob: bytes | None = None


class MemoryDatabase:
    """SQLite3 wrapper managing long-term owner memories and conversation history with automatic connection closing."""

    def __init__(self, config: LaxConfig) -> None:
        self.config = config
        self.db_path: Path = self.config.resolve_path(
            self.config.get("memory", "db_path", "data/memory/lax_memory.sqlite3")
        )
        self.schema_path: Path = self.config.resolve_path(
            self.config.get("memory", "schema_path", "lax/memory/schema.sql")
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite3 connection that commits on success and always calls conn.close() on exit."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)

    def add_memory(
        self,
        content: str,
        category: str = "preference",
        importance: float = 0.7,
        embedding_blob: bytes | None = None,
    ) -> int:
        """Insert a new memory or update importance if identical content exists."""
        cleaned = content.strip()
        if not cleaned:
            return -1
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, importance FROM memories WHERE content = ? AND is_deleted = 0",
                (cleaned,),
            ).fetchone()
            if existing:
                mem_id = int(existing["id"])
                new_imp = min(1.0, max(float(existing["importance"]), importance) + 0.05)
                conn.execute(
                    "UPDATE memories SET importance = ?, last_accessed_at = ? WHERE id = ?",
                    (new_imp, now, mem_id),
                )
                return mem_id

            cur = conn.execute(
                """
                INSERT INTO memories (category, content, importance, embedding_blob, created_at, last_accessed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (category, cleaned, float(importance), embedding_blob, now, now),
            )
            return int(cur.lastrowid or -1)

    def log_chat_turn(self, role: str, message: str, emotion: str = "neutral") -> None:
        """Persist a conversation turn for future idle consolidation."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_history (role, message, emotion, consolidated, created_at) VALUES (?, ?, ?, 0, ?)",
                (role, message.strip(), emotion, time.time()),
            )

    @staticmethod
    def _purge_matching_chat_history(conn: sqlite3.Connection, memory_contents: list[str], topic: str = "") -> None:
        """Delete matching unconsolidated/historical user lines from chat_history so forgotten facts never resurface."""
        if topic.strip():
            conn.execute(
                "DELETE FROM chat_history WHERE LOWER(message) LIKE ?",
                (f"%{topic.strip().lower()}%",),
            )
        for content in memory_contents:
            raw = content.strip()
            if raw.lower().startswith("owner said:"):
                raw = raw[len("owner said:") :].strip()
            elif raw.lower().startswith("owner "):
                raw = raw[len("owner ") :].strip()
            if len(raw) >= 4:
                conn.execute(
                    "DELETE FROM chat_history WHERE LOWER(message) LIKE ?",
                    (f"%{raw.lower()}%",),
                )

    def delete_memory_by_id(self, memory_id: int) -> bool:
        """Delete a specific memory record (GUI or voice deletion) and scrub matching chat_history lines."""
        with self._connect() as conn:
            row = conn.execute("SELECT content FROM memories WHERE id = ?", (memory_id,)).fetchone()
            contents = [str(row["content"])] if row else []
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            if cur.rowcount > 0 and contents:
                self._purge_matching_chat_history(conn, contents)
            return cur.rowcount > 0

    def update_memory_content(self, memory_id: int, new_content: str, category: str | None = None) -> bool:
        """Correct an existing memory entry from GUI or voice command."""
        cleaned = new_content.strip()
        if not cleaned:
            return False
        with self._connect() as conn:
            if category:
                cur = conn.execute(
                    "UPDATE memories SET content = ?, category = ?, last_accessed_at = ? WHERE id = ?",
                    (cleaned, category, time.time(), memory_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE memories SET content = ?, last_accessed_at = ? WHERE id = ?",
                    (cleaned, time.time(), memory_id),
                )
            return cur.rowcount > 0

    def forget_matching_or_recent(self, query_topic: str = "") -> int:
        """Handle 'forget that' or 'forget about <topic>' voice commands and delete matching chat_history rows."""
        cleaned = query_topic.strip()
        with self._connect() as conn:
            if cleaned:
                safe_q = '"' + cleaned.replace('"', " ") + '"'
                rows = conn.execute(
                    """
                    SELECT m.id, m.content FROM memories m
                    JOIN memories_fts f ON m.id = f.rowid
                    WHERE memories_fts MATCH ?
                    ORDER BY m.created_at DESC LIMIT 3
                    """,
                    (safe_q,),
                ).fetchall()
                ids = [int(r["id"]) for r in rows]
                contents = [str(r["content"]) for r in rows]
            else:
                row = conn.execute(
                    "SELECT id, content FROM memories WHERE is_deleted = 0 ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                ids = [int(row["id"])] if row else []
                contents = [str(row["content"])] if row else []

            if not ids:
                if cleaned:
                    self._purge_matching_chat_history(conn, [], topic=cleaned)
                return 0
            placeholders = ",".join("?" for _ in ids)
            cur = conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
            self._purge_matching_chat_history(conn, contents, topic=cleaned)
            return cur.rowcount

    def list_all_memories(self, limit: int = 100) -> list[MemoryRecord]:
        """List stored memories ordered by importance and recency for the GUI Memory Inspector."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, importance, created_at, last_accessed_at, access_count, embedding_blob
                FROM memories
                WHERE is_deleted = 0
                ORDER BY importance DESC, last_accessed_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            MemoryRecord(
                id=int(r["id"]),
                category=str(r["category"]),
                content=str(r["content"]),
                importance=float(r["importance"]),
                created_at=float(r["created_at"]),
                last_accessed_at=float(r["last_accessed_at"]),
                access_count=int(r["access_count"]),
                embedding_blob=r["embedding_blob"],
            )
            for r in rows
        ]

    def search_fts(self, fts_query: str, limit: int = 15) -> list[MemoryRecord]:
        """Run an FTS5 BM25 query against stored memories. Returns [] if the query has no meaningful content tokens."""
        stopwords = {
            "the", "and", "for", "that", "this", "with", "you", "your", "are", "was",
            "were", "have", "has", "had", "not", "but", "what", "how", "why", "who",
            "when", "where", "can", "will", "just", "hey", "lax", "okay", "yes", "yeah",
        }
        tokens = [
            t.lower()
            for t in "".join(c if c.isalnum() else " " for c in fts_query).split()
            if len(t) > 2 and t.lower() not in stopwords
        ]
        # Short filler replies like "ok", "yes", "hey lax" have no content tokens -> do NOT pull in unrelated memories!
        if not tokens:
            return []

        match_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.category, m.content, m.importance, m.created_at,
                       m.last_accessed_at, m.access_count, m.embedding_blob
                FROM memories m
                JOIN memories_fts f ON m.id = f.rowid
                WHERE memories_fts MATCH ? AND m.is_deleted = 0
                ORDER BY bm25(memories_fts) ASC
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
        return [
            MemoryRecord(
                id=int(r["id"]),
                category=str(r["category"]),
                content=str(r["content"]),
                importance=float(r["importance"]),
                created_at=float(r["created_at"]),
                last_accessed_at=float(r["last_accessed_at"]),
                access_count=int(r["access_count"]),
                embedding_blob=r["embedding_blob"],
            )
            for r in rows
        ]

    def mark_accessed(self, memory_ids: list[int]) -> None:
        """Update last_accessed_at and increment access_count for injected memories."""
        if not memory_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in memory_ids)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE memories
                SET last_accessed_at = ?, access_count = access_count + 1
                WHERE id IN ({placeholders})
                """,
                [now, *memory_ids],
            )

    def fetch_unconsolidated_chats(self, limit: int = 30) -> list[tuple[int, str, str]]:
        """Fetch old chat turns that have not yet been summarized into long-term facts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, message
                FROM chat_history
                WHERE consolidated = 0
                ORDER BY id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [(int(r["id"]), str(r["role"]), str(r["message"])) for r in rows]

    def mark_chats_consolidated(self, chat_ids: list[int]) -> None:
        """Mark chat history rows as consolidated."""
        if not chat_ids:
            return
        placeholders = ",".join("?" for _ in chat_ids)
        with self._connect() as conn:
            conn.execute(f"UPDATE chat_history SET consolidated = 1 WHERE id IN ({placeholders})", chat_ids)
