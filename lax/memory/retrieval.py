"""Memory Retrieval: FTS5 search + importance decay + optional MiniLM int8 ONNX cosine reranking (3-5 memories)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from lax.brain.emotion import wordpiece_tokenize
from lax.core.config import LaxConfig
from lax.memory.db import MemoryDatabase, MemoryRecord

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]


class OptionalOnnxEmbedder:
    """Lightweight int8 MiniLM ONNX sentence embedder using onnxruntime, WordPiece tokenization, and numpy (no PyTorch)."""

    def __init__(self, model_path: Path, vocab_path: Path) -> None:
        self.available: bool = False
        self._session: Any = None
        self._vocab: dict[str, int] = {}
        self._anchor_cache: dict[str, np.ndarray] = {}

        if ort is None or not model_path.is_file() or not vocab_path.is_file():
            return

        try:
            self._vocab = {
                line.strip(): idx
                for idx, line in enumerate(vocab_path.read_text(encoding="utf-8").splitlines())
            }
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.available = True
        except Exception:
            self.available = False

    def encode(self, text: str, max_len: int = 64) -> np.ndarray | None:
        """Tokenize with greedy BERT WordPiece vocab and compute normalized float32 embedding vector."""
        if not self.available or self._session is None:
            return None

        token_ids = wordpiece_tokenize(text, self._vocab, max_len=max_len)
        seq_len = len(token_ids)

        input_ids = np.array([token_ids], dtype=np.int64)
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        token_type_ids = np.zeros((1, seq_len), dtype=np.int64)

        try:
            inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            input_names = {inp.name for inp in self._session.get_inputs()}
            if "token_type_ids" in input_names:
                inputs["token_type_ids"] = token_type_ids

            outputs = self._session.run(None, inputs)
            hidden = outputs[0]  # (1, seq_len, hidden_dim)
            vec = np.mean(hidden[0], axis=0).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec /= norm
            return vec
        except Exception:
            return None

    def max_cosine_similarity(self, text: str, anchor_phrases: tuple[str, ...]) -> float:
        """Return the highest cosine similarity between text and a tuple of anchor phrases (0.0 if model absent)."""
        if not self.available:
            return 0.0
        q_vec = self.encode(text)
        if q_vec is None:
            return 0.0
        best = 0.0
        for phrase in anchor_phrases:
            a_vec = self._anchor_cache.get(phrase)
            if a_vec is None:
                a_vec = self.encode(phrase)
                if a_vec is not None:
                    self._anchor_cache[phrase] = a_vec
            if a_vec is not None and a_vec.shape == q_vec.shape:
                sim = float(np.dot(q_vec, a_vec))
                if sim > best:
                    best = sim
        return best


class MemoryRetriever:
    """Retrieves the top 3 to 5 most relevant memories combining FTS5, time decay, and optional ONNX embeddings."""

    def __init__(self, config: LaxConfig, db: MemoryDatabase) -> None:
        self.config = config
        self.db = db
        self.max_injected: int = min(5, max(3, int(self.config.get("memory", "max_injected_memories", 4))))
        self.decay_rate: float = float(self.config.get("memory", "decay_rate_per_day", 0.03))

        onnx_path = self.config.resolve_path(
            self.config.get("memory", "embedding_onnx_path", "models/memory/all-MiniLM-L6-v2-int8.onnx")
        )
        vocab_path = self.config.resolve_path(
            self.config.get("memory", "embedding_vocab_path", "models/memory/vocab.txt")
        )
        self.embedder = OptionalOnnxEmbedder(onnx_path, vocab_path)

    def encode_for_storage(self, text: str) -> bytes | None:
        """Compute optional int8 ONNX embedding bytes when saving a new memory."""
        vec = self.embedder.encode(text)
        return vec.tobytes() if vec is not None else None

    def retrieve_relevant(self, query_text: str) -> list[str]:
        """Return 3 to 5 relevant memory strings scored by FTS5 match, importance decay, and cosine similarity."""
        candidates: list[MemoryRecord] = self.db.search_fts(query_text, limit=16)
        if not candidates:
            return []

        now = time.time()
        query_vec = self.embedder.encode(query_text)

        scored: list[tuple[float, MemoryRecord]] = []
        for idx, rec in enumerate(candidates):
            age_days = max(0.0, (now - rec.last_accessed_at) / 86400.0)
            decayed_importance = rec.importance * math.exp(-self.decay_rate * age_days)
            fts_rank_score = 1.0 / (1.0 + idx * 0.25)
            access_bonus = min(0.2, rec.access_count * 0.02)

            semantic_score = 0.0
            if query_vec is not None and rec.embedding_blob:
                mem_vec = np.frombuffer(rec.embedding_blob, dtype=np.float32)
                if mem_vec.shape == query_vec.shape:
                    semantic_score = float(np.dot(query_vec, mem_vec))

            total_score = (0.45 * fts_rank_score) + (0.35 * decayed_importance) + (0.20 * semantic_score) + access_bonus
            scored.append((total_score, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [rec for _, rec in scored[: self.max_injected]]
        self.db.mark_accessed([r.id for r in selected])
        return [f"[{r.category}] {r.content}" for r in selected]
