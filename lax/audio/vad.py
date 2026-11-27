"""Silero VAD wrapper via sherpa-onnx with energy-based fallback so idle CPU stays under 10%."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


class VoiceActivityDetector:
    """Detects speech start, active speech frames, and utterance completion using sherpa-onnx Silero VAD."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.threshold: float = float(self.config.get("vad", "threshold", 0.50))
        self.min_silence: float = float(self.config.get("vad", "min_silence_duration", 0.55))
        self.min_speech: float = float(self.config.get("vad", "min_speech_duration", 0.25))
        self.window_size: int = int(self.config.get("vad", "window_size", 512))

        self._vad: Any = None
        self._in_speech: bool = False
        self._fallback_buffer: list[np.ndarray] = []
        self._silence_frames: int = 0
        self._init_sherpa_vad()

    def _init_sherpa_vad(self) -> None:
        model_path: Path = self.config.resolve_path(
            self.config.get("vad", "model_path", "models/sherpa/silero_vad.onnx")
        )
        if sherpa_onnx is None or not model_path.is_file():
            self.logger.info("sherpa-onnx Silero VAD model not found at %s; using fast RMS energy VAD.", model_path)
            return

        try:
            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = str(model_path)
            vad_cfg.silero_vad.threshold = self.threshold
            vad_cfg.silero_vad.min_silence_duration = self.min_silence
            vad_cfg.silero_vad.min_speech_duration = self.min_speech
            vad_cfg.silero_vad.window_size = self.window_size
            vad_cfg.sample_rate = self.sample_rate
            vad_cfg.num_threads = 1
            vad_cfg.provider = "cpu"
            self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
            self.logger.info("Initialized sherpa-onnx Silero VAD (%s).", model_path.name)
        except Exception as exc:
            self.logger.warning("Failed to initialize sherpa-onnx VAD: %s", exc)
            self._vad = None

    def reset(self) -> None:
        """Reset internal VAD buffers."""
        self._in_speech = False
        self._fallback_buffer.clear()
        self._silence_frames = 0
        if self._vad is not None:
            try:
                self._vad.reset()
            except Exception:
                pass

    def process_frame(self, frame: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """Feed one float32 audio frame. Returns (is_speech_active, completed_utterance_pcm_or_None)."""
        if self._vad is not None:
            self._vad.accept_waveform(frame.tolist())
            is_active = bool(self._vad.is_speech_detected())
            completed_pcm: np.ndarray | None = None
            if not self._vad.empty():
                samples = np.array(self._vad.front.samples, dtype=np.float32)
                self._vad.pop()
                completed_pcm = samples
            return is_active, completed_pcm

        # Fast numpy RMS energy fallback when ONNX model file is not yet downloaded
        rms = float(np.sqrt(np.mean(frame**2) + 1e-10))
        speech_energy_threshold = 0.022
        max_silence_frames = int((self.min_silence * 1000.0) / 30.0)
        min_speech_frames = max(3, int((self.min_speech * 1000.0) / 30.0))

        if rms >= speech_energy_threshold:
            self._in_speech = True
            self._silence_frames = 0
            self._fallback_buffer.append(frame)
            return True, None

        if self._in_speech:
            self._fallback_buffer.append(frame)
            self._silence_frames += 1
            if self._silence_frames >= max_silence_frames:
                utterance = (
                    np.concatenate(self._fallback_buffer)
                    if len(self._fallback_buffer) >= min_speech_frames
                    else None
                )
                self.reset()
                return False, utterance
            return True, None

        return False, None
