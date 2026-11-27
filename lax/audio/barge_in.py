"""Barge-In Monitor: interrupts LAX while she is speaking if VAD + owner speaker verification trigger."""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from lax.audio.speaker import SpeakerVerifier
from lax.core.config import LaxConfig


class BargeInController:
    """Listens while LAX speaks; stops playback, clears TTS queue, and cancels LLM generation when owner interrupts."""

    def __init__(
        self,
        config: LaxConfig,
        speaker_verifier: SpeakerVerifier,
        logger: logging.Logger,
        on_barge_in: Callable[[np.ndarray], None],
    ) -> None:
        self.config = config
        self.speaker_verifier = speaker_verifier
        self.logger = logger
        self._on_barge_in = on_barge_in

        self.enabled: bool = bool(self.config.get("audio", "barge_in_enabled", True))
        self.headphone_mode: bool = bool(self.config.get("audio", "headphone_mode", False))
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))

        self._active_frames: list[np.ndarray] = []
        # Require ~450ms of voiced audio during playback before running owner speaker verification
        self._min_verify_samples: int = int(self.sample_rate * 0.45)

    def reset(self) -> None:
        """Clear accumulated barge-in candidate buffer."""
        self._active_frames.clear()

    def process_during_speaking(self, frame: np.ndarray, vad_is_speech: bool, current_playback_rms: float) -> bool:
        """Evaluate microphone frame while LAX is in SPEAKING state. Returns True if barge-in triggered."""
        if not self.enabled:
            return False

        # In open-speaker mode (not headphones), require mic RMS to exceed speaker bleed before accumulating
        if not self.headphone_mode:
            mic_rms = float(np.sqrt(np.mean(frame**2) + 1e-10))
            if mic_rms < max(0.035, current_playback_rms * 1.15):
                self._active_frames.clear()
                return False

        if not vad_is_speech:
            self._active_frames.clear()
            return False

        self._active_frames.append(frame)
        accumulated = np.concatenate(self._active_frames)
        if accumulated.shape[0] < self._min_verify_samples:
            return False

        # Verify that the interrupting voice is actually the owner (and not LAX's own voice or background noise)
        verified, score = self.speaker_verifier.verify_utterance(accumulated)
        self._active_frames.clear()

        if verified:
            self.logger.info("Barge-in confirmed by owner voice (cosine=%.3f). Interrupting playback & LLM.", score)
            self._on_barge_in(accumulated)
            return True

        return False
