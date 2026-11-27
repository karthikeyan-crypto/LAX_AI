"""Conversational context manager maintaining short-term turns and injecting 3-5 FTS5 memories."""

from __future__ import annotations

from collections import deque

from lax.brain.emotion import EmotionEstimator, EmotionSignal
from lax.brain.persona import PersonaDecision, PersonaEngine
from lax.core.config import LaxConfig
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever


class ConversationContext:
    """Manages the sliding window of short-term chat turns and combines persona + memory + emotion."""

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
        """Prepare the full message array for llama-server along with persona and emotion decisions."""
        emotion = self.emotion_estimator.estimate(user_text, audio_pcm=audio_pcm, sample_rate=sample_rate)
        relevant_memories = self.memory_retriever.retrieve_relevant(user_text)
        decision = self.persona.evaluate_turn(
            user_text=user_text,
            detected_emotion=emotion.dominant,
            injected_memories=relevant_memories,
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": decision.system_prompt},
            *list(self._history),
            {"role": "user", "content": user_text},
        ]
        return decision, emotion, messages

    def record_completed_turn(self, user_text: str, assistant_reply: str, emotion_name: str = "neutral") -> None:
        """Append completed user and assistant turns to short-term window and SQLite log."""
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": assistant_reply})
        self.memory_db.log_chat_turn("user", user_text, emotion=emotion_name)
        self.memory_db.log_chat_turn("assistant", assistant_reply, emotion="neutral")
