"""In-process Piper VITS TTS via sherpa-onnx (zero process spawn overhead per sentence) with piper.exe fallback."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from lax.brain.llm_client import sanitize_for_tts
from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


class PiperTtsEngine:
    """Synthesizes speech sentence by sentence in-process using sherpa_onnx.OfflineTts (VITS/Piper) or piper.exe fallback."""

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
        self.tokens_path: Path = self.config.resolve_path(
            self.config.get("tts", "tokens_path", "models/piper/tokens.txt")
        )
        self.espeak_data_dir: Path = self.config.resolve_path(
            self.config.get("tts", "espeak_data_dir", "models/piper/espeak-ng-data")
        )
        self.sample_rate: int = int(self.config.get("tts", "sample_rate", 22050))
        self.length_scale: float = float(self.config.get("tts", "length_scale", 0.96))
        self.noise_scale: float = float(self.config.get("tts", "noise_scale", 0.667))
        self.noise_w: float = float(self.config.get("tts", "noise_w", 0.8))

        self._sherpa_tts: Any = None
        self._init_in_process_sherpa_tts()

    def _init_in_process_sherpa_tts(self) -> None:
        """Keep the Piper VITS ONNX model warm in RAM inside the Speech Process via sherpa_onnx.OfflineTts."""
        if sherpa_onnx is None or not self.model_path.is_file():
            return

        tokens_file = self.tokens_path if self.tokens_path.is_file() else (self.model_path.parent / "tokens.txt")
        data_dir = self.espeak_data_dir if self.espeak_data_dir.is_dir() else (self.model_path.parent / "espeak-ng-data")

        if not tokens_file.is_file():
            self.logger.info(
                "sherpa-onnx TTS tokens.txt not found at %s; will use piper.exe binary if available.",
                tokens_file,
            )
            return

        try:
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(self.model_path),
                lexicon="",
                tokens=str(tokens_file),
                data_dir=str(data_dir) if data_dir.is_dir() else "",
                noise_scale=self.noise_scale,
                noise_scale_w=self.noise_w,
                length_scale=self.length_scale,
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits_cfg,
                num_threads=2,
                debug=False,
                provider="cpu",
            )
            tts_cfg = sherpa_onnx.OfflineTtsConfig(
                model=model_cfg,
                max_num_sentences=1,
            )
            self._sherpa_tts = sherpa_onnx.OfflineTts(tts_cfg)
            self.sample_rate = int(self._sherpa_tts.sample_rate)
            self.logger.info(
                "Loaded in-process sherpa-onnx Piper VITS voice (%s @ %d Hz).",
                self.model_path.name,
                self.sample_rate,
            )
        except Exception as exc:
            self.logger.warning("Failed to load in-process sherpa-onnx TTS (%s); falling back to piper.exe.", exc)
            self._sherpa_tts = None

    @property
    def is_available(self) -> bool:
        """Return True if either in-process sherpa-onnx TTS or piper.exe + ONNX model is ready."""
        return self._sherpa_tts is not None or (self.piper_bin.is_file() and self.model_path.is_file())

    def synthesize_sentence(self, sentence: str) -> np.ndarray:
        """Sanitize emojis and synthesize a single sentence into a mono float32 PCM numpy array."""
        cleaned = sanitize_for_tts(sentence)
        if not cleaned or not self.is_available:
            return np.zeros(0, dtype=np.float32)

        # 1. Primary path: In-process sherpa-onnx VITS Piper (zero subprocess startup cost)
        if self._sherpa_tts is not None:
            try:
                speed = 1.0 / max(0.5, self.length_scale)
                audio = self._sherpa_tts.generate(cleaned, sid=0, speed=speed)
                if audio and len(audio.samples) > 0:
                    return np.array(audio.samples, dtype=np.float32)
            except Exception as exc:
                self.logger.error("In-process sherpa-onnx TTS error: %s", exc)

        # 2. Fallback path: piper.exe subprocess if tokens.txt/espeak-ng-data wasn't bundled
        if not (self.piper_bin.is_file() and self.model_path.is_file()):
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
                stderr=subprocess.DEVNULL,
                timeout=15.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                return np.zeros(0, dtype=np.float32)

            pcm_int16 = np.frombuffer(proc.stdout, dtype=np.int16)
            return pcm_int16.astype(np.float32) / 32768.0
        except Exception as exc:
            self.logger.error("Piper TTS synthesis failed: %s", exc)
            return np.zeros(0, dtype=np.float32)
