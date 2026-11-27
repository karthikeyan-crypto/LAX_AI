"""Wake word detector ('Hey LAX') using sherpa-onnx KeywordSpotter plus pure-Python transcript fallback."""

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

WAKE_PREFIXES: tuple[str, ...] = ("hey lax", "hi lax", "okay lax", "lax")


def match_wake_transcript_prefix(transcript: str) -> tuple[bool, str]:
    """Pure-string wake prefix matcher so the Speech Process never needs to instantiate a second ONNX KeywordSpotter."""
    lower = transcript.lower().strip()
    for p in WAKE_PREFIXES:
        if lower.startswith(p):
            remainder = transcript[len(p) :].lstrip(" ,.!?")
            return True, remainder
    return False, transcript


class WakeWordSpotter:
    """Listens continuously with minimal CPU (<10% idle target) for the 'Hey LAX' keyword."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.enabled: bool = bool(self.config.get("wakeword", "enabled", True))
        self.phrase: str = str(self.config.get("wakeword", "phrase", "Hey LAX"))
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))

        self._kws: Any = None
        self._stream: Any = None
        self._init_spotter()

    def _init_spotter(self) -> None:
        if not self.enabled or sherpa_onnx is None:
            return

        model_dir: Path = self.config.resolve_path(
            self.config.get("wakeword", "model_dir", "models/sherpa/kws-zipformer-en")
        )
        keywords_file: Path = self.config.resolve_path(
            self.config.get("wakeword", "keywords_file", "models/sherpa/keywords.txt")
        )

        encoder = model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        decoder = model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        joiner = model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        tokens = model_dir / "tokens.txt"

        if not (encoder.is_file() and decoder.is_file() and joiner.is_file() and tokens.is_file()):
            self.logger.info("sherpa-onnx KWS models not yet present at %s.", model_dir)
            return

        try:
            self._kws = sherpa_onnx.KeywordSpotter(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                keywords_file=str(keywords_file),
                num_threads=1,
                provider="cpu",
                keywords_score=float(self.config.get("wakeword", "keywords_score", 1.5)),
                keywords_threshold=float(self.config.get("wakeword", "keywords_threshold", 0.25)),
            )
            self._stream = self._kws.create_stream()
            self.logger.info("Initialized sherpa-onnx WakeWordSpotter for '%s'.", self.phrase)
        except Exception as exc:
            self.logger.warning("Failed to initialize KeywordSpotter: %s", exc)
            self._kws = None

    @property
    def is_ready(self) -> bool:
        """Return True if the hardware KWS model is loaded."""
        return self._kws is not None and self._stream is not None

    def accept_frame(self, frame: np.ndarray) -> bool:
        """Process one audio frame and return True if 'Hey LAX' was spotted."""
        if not self.is_ready:
            return False
        self._stream.accept_waveform(self.sample_rate, frame.tolist())
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
        result = self._kws.get_result(self._stream).strip()
        if result:
            self.logger.info("Wake word detected: %s", result)
            self._kws.reset_stream(self._stream)
            return True
        return False

    @staticmethod
    def match_transcript_fallback(transcript: str) -> tuple[bool, str]:
        """Static wrapper around match_wake_transcript_prefix."""
        return match_wake_transcript_prefix(transcript)
