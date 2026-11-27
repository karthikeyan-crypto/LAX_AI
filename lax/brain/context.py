"""Conversational context manager with strict token budget pruning and post-history dynamic context for KV prefix caching."""

from __future__ import annotations

from collections import deque
from typing import Any

from lax.brain.emotion import EmotionEstimator, EmotionSignal
from lax.brain.persona import PersonaDecision, PersonaEngine
from lax.core.config import LaxConfig
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever


def estimate_token_count(text: str) -> int:
    """Conservative token estimator (~3.5 chars/token + message framing overhead) for 1536 context budget enforcement."""
    if not text:
        return 0
    return max(1, len(text) // 3) + 6


class ConversationContext:
    """Manages the sliding window of short-term chat turns, enforces token budget, and combines persona + memory + emotion."""

    def __init__(
        self,
        config: LaxConfig,
        persona: PersonaEngine,
        emotion_estimator: EmotionEstimator,
        memory_db: MemoryDatabase,
        memory_retriever: MemoryRetriever,
    ) -> None:
        self.config = config
        self.persona = persona
        self.emotion_estimator = emotion_estimator
        self.memory_db = memory_db
        self.memory_retriever = memory_retriever

        max_turns: int = int(self.config.get("memory", "short_term_turns", 8))
        self._history: deque[dict[str, str]] = deque(maxlen=max_turns * 2)

    def clear_short_term(self) -> None:
        """Clear the in-RAM short-term sliding history."""
        self._history.clear()

    def build_turn_messages(
        self,
        user_text: str,
        audio_pcm: Any = None,
        sample_rate: int = 16000,
    ) -> tuple[PersonaDecision, EmotionSignal, list[dict[str, str]]]:
        """Build messages with invariant system prompt + token-budgeted history + dynamic mood/memory suffix on the current turn."""
        emotion = self.emotion_estimator.estimate(user_text, audio_pcm=audio_pcm, sample_rate=sample_rate)
        relevant_memories = self.memory_retriever.retrieve_relevant(user_text)
        decision = self.persona.evaluate_turn(
            user_text=user_text,
            detected_emotion=emotion.dominant,
            injected_memories=relevant_memories,
        )

        augmented_user_content = (
            f"{user_text}\n\n{decision.dynamic_turn_suffix}"
            if decision.dynamic_turn_suffix
            else user_text
        )

        ctx_size = int(self.config.get("llm", "ctx_size", 1536))
        max_completion = int(self.config.get("llm", "max_tokens", 160))
        configured_budget = int(self.config.get("llm", "max_prompt_tokens_budget", 1150))
        prompt_token_budget = min(configured_budget, ctx_size - max_completion - 48)

        fixed_tokens = (
            estimate_token_count(decision.static_system_prompt)
            + estimate_token_count(augmented_user_content)
        )

        # Prune oldest history pairs if total estimated prompt tokens exceed prompt_token_budget
        while len(self._history) >= 2:
            history_tokens = sum(estimate_token_count(m["content"]) for m in self._history)
            if (fixed_tokens + history_tokens) <= prompt_token_budget:
                break
            self._history.popleft()
            if self._history:
                self._history.popleft()

        messages: list[dict[str, str]] = [
            {"role": "system", "content": decision.static_system_prompt},
            *list(self._history),
            {"role": "user", "content": augmented_user_content},
        ]
        return decision, emotion, messages

    def record_completed_turn(self, user_text: str, assistant_reply: str, emotion_name: str = "neutral") -> None:
        """Append clean user text (without dynamic suffix) and assistant reply to short-term window and SQLite log."""
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": assistant_reply})
        self.memory_db.log_chat_turn("user", user_text, emotion=emotion_name)
        self.memory_db.log_chat_turn("assistant", assistant_reply, emotion="neutral")
