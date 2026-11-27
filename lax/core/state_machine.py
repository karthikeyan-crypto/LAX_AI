"""LAX Finite State Machine enforcing IDLE -> WAKE -> LISTENING -> THINKING -> SPEAKING -> INTERRUPTED -> IDLE."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Callable


class LaxState(str, enum.Enum):
    """Canonical runtime states for LAX."""

    IDLE = "IDLE"
    WAKE = "WAKE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


ALLOWED_TRANSITIONS: dict[LaxState, set[LaxState]] = {
    LaxState.IDLE: {LaxState.WAKE, LaxState.LISTENING, LaxState.THINKING, LaxState.INTERRUPTED},
    LaxState.WAKE: {LaxState.LISTENING, LaxState.THINKING, LaxState.INTERRUPTED, LaxState.IDLE},
    LaxState.LISTENING: {LaxState.WAKE, LaxState.THINKING, LaxState.INTERRUPTED, LaxState.IDLE},
    LaxState.THINKING: {LaxState.SPEAKING, LaxState.INTERRUPTED, LaxState.LISTENING, LaxState.IDLE},
    LaxState.SPEAKING: {LaxState.THINKING, LaxState.INTERRUPTED, LaxState.LISTENING, LaxState.IDLE},
    LaxState.INTERRUPTED: {LaxState.IDLE, LaxState.WAKE, LaxState.LISTENING, LaxState.THINKING},
}


@dataclass(frozen=True)
class StateTransitionEvent:
    """Audit record of a state transition."""

    previous: LaxState
    current: LaxState
    reason: str
    timestamp: float


class StateMachine:
    """Deterministic state machine managing LAX conversational lifecycle."""

    def __init__(self, on_change: Callable[[StateTransitionEvent], None] | None = None) -> None:
        self._state: LaxState = LaxState.IDLE
        self._last_changed_at: float = time.monotonic()
        self._on_change = on_change

    @property
    def state(self) -> LaxState:
        """Return the current LAX state."""
        return self._state

    @property
    def seconds_in_current_state(self) -> float:
        """Return elapsed seconds spent in the current state."""
        return time.monotonic() - self._last_changed_at

    def can_transition(self, target: LaxState) -> bool:
        """Return True if transitioning from the current state to target is valid."""
        if target == self._state:
            return True
        return target in ALLOWED_TRANSITIONS.get(self._state, set())

    def transition(self, target: LaxState, reason: str = "") -> StateTransitionEvent:
        """Transition to target state, raising ValueError if illegal unless forced to IDLE."""
        if target == self._state:
            return StateTransitionEvent(
                previous=self._state,
                current=self._state,
                reason=reason,
                timestamp=time.time(),
            )

        if not self.can_transition(target) and target != LaxState.IDLE:
            raise ValueError(f"Illegal LAX state transition: {self._state.value} -> {target.value} ({reason})")

        prev = self._state
        self._state = target
        self._last_changed_at = time.monotonic()
        event = StateTransitionEvent(
            previous=prev,
            current=target,
            reason=reason,
            timestamp=time.time(),
        )
        if self._on_change is not None:
            self._on_change(event)
        return event
