"""Piper TTS (ONNX) sentence-by-sentence voice synthesizer."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

from lax.core.config import LaxConfig


class PiperTtsEngine:
    """Synthesizes speech sentence by sentence using the local Piper ONNX binary."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.piper_bin: Path = self.config.resolve_path(
            self.config.get("tts", "piper_binary", "models/piper/piper.exe")
        )
        self.model_path: Path = self.config.resolve_path(
            self.config.get("tts", "model_path", "models/piper/en_US-amy-medium.onnx")
        )
        self.config_path: Path = self.config.resolve_path(
            self.config.get("tts", "config_path", "models/piper/en_US-amy-medium.onnx.json")
        )
        self.sample_rate: int = int(self.config.get("tts", "sample_rate", 22050))
        self.length_scale: float = float(self.config.get("tts", "length_scale", 0.96))
        self.noise_scale: float = float(self.config.get("tts", "noise_scale", 0.667))
        self.noise_w: float = float(self.config.get("tts", "noise_w", 0.8))

    @property
    def is_available(self) -> bool:
        """Return True if piper.exe and the ONNX voice model exist on disk."""
        return self.piper_bin.is_file() and self.model_path.is_file()

    def synthesize_sentence(self, sentence: str) -> np.ndarray:
        """Synthesize a single sentence into a mono float32 PCM numpy array."""
        cleaned = sentence.strip()
        if not cleaned or not self.is_available:
            return np.zeros(0, dtype=np.float32)

        cmd: list[str] = [
            str(self.piper_bin),
            "--model",
            str(self.model_path),
            "--config",
            str(self.config_path),
            "--output-raw",
            "--length_scale",
            str(self.length_scale),
            "--noise_scale",
            str(self.noise_scale),
            "--noise_w",
            str(self.noise_w),
        ]

        try:
            proc = subprocess.run(
                cmd,
                input=cleaned.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                err_msg = proc.stderr.decode("utf-8", errors="replace")[:200]
                self.logger.warning("Piper TTS returned code %d: %s", proc.returncode, err_msg)
                return np.zeros(0, dtype=np.float32)

            pcm_int16 = np.frombuffer(proc.stdout, dtype=np.int16)
            pcm_float32 = pcm_int16.astype(np.float32) / 32768.0
            return pcm_float32
        except Exception as exc:
            self.logger.error("Piper TTS synthesis failed: %s", exc)
            return np.zeros(0, dtype=np.float32)
