"""In-process Piper VITS TTS via sherpa-onnx (no unrequested piper.exe subprocess fallback)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]

EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def sanitize_for_tts(text: str) -> str:
    """Strip emojis and normalize whitespace before passing a sentence to Piper VITS TTS."""
    no_emoji = EMOJI_STRIP_RE.sub("", text)
    return re.sub(r"\s+", " ", no_emoji).strip()


class PiperTtsEngine:
    """Synthesizes speech sentence by sentence in-process using sherpa_onnx.OfflineTts (Piper VITS ONNX)."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.model_path: Path = self.config.resolve_path(
            self.config.get("tts", "model_path", "models/piper/en_US-amy-medium.onnx")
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
        """Keep the sherpa-onnx Piper VITS package (model.onnx + tokens.txt + espeak-ng-data) warm in RAM."""
        if sherpa_onnx is None or not self.model_path.is_file():
            self.logger.warning("sherpa-onnx Piper VITS model not found at %s.", self.model_path)
            return

        tokens_file = self.tokens_path if self.tokens_path.is_file() else (self.model_path.parent / "tokens.txt")
        data_dir = self.espeak_data_dir if self.espeak_data_dir.is_dir() else (self.model_path.parent / "espeak-ng-data")

        if not tokens_file.is_file() or not data_dir.is_dir():
            self.logger.warning(
                "sherpa-onnx Piper VITS package incomplete (missing %s or %s).",
                tokens_file,
                data_dir,
            )
            return

        try:
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(self.model_path),
                lexicon=str(self.model_path.parent / "lexicon-en-us.txt"),
                tokens=str(tokens_file),
                data_dir=str(data_dir),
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
            self.logger.error("Failed to load in-process sherpa-onnx Piper TTS: %s", exc)
            self._sherpa_tts = None

    @property
    def is_available(self) -> bool:
        """Return True if the in-process sherpa-onnx Piper VITS model is loaded."""
        return self._sherpa_tts is not None

    def synthesize_sentence(self, sentence: str) -> np.ndarray:
        """Sanitize emojis and synthesize a single sentence into a mono float32 PCM numpy array."""
        cleaned = sanitize_for_tts(sentence)
        if not cleaned or not self.is_available:
            return np.zeros(0, dtype=np.float32)

        try:
            audio = self._sherpa_tts.generate(cleaned, sid=0, speed=1.0)
            if audio and len(audio.samples) > 0:
                return np.array(audio.samples, dtype=np.float32)
        except Exception as exc:
            self.logger.error("In-process sherpa-onnx TTS error: %s", exc)

        return np.zeros(0, dtype=np.float32)
