"""Wake word detector ('Hey LAX') using sherpa-onnx English GigaSpeech KeywordSpotter (no VAD+ASR idle fallback)."""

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

LEADING_WAKE_RE = re.compile(
    r"^\s*(?:hey\s+lax|hi\s+lax|okay\s+lax|ok\s+lax|lax)\b[\s,.!?]*",
    re.I,
)


def strip_leading_wake_phrase(transcript: str) -> str:
    """Strip any leading 'Hey LAX' tokens captured in the post-wake utterance so templates and confirmations match cleanly."""
    return LEADING_WAKE_RE.sub("", transcript).strip()


class WakeWordSpotter:
    """Listens continuously with minimal CPU (<10% idle target) for the 'Hey LAX' keyword using English GigaSpeech KWS."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.enabled: bool = bool(self.config.get("wakeword", "enabled", True))
        self.phrase: str = str(self.config.get("wakeword", "phrase", "Hey LAX"))
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))

        self._kws: Any = None
        self._stream: Any = None
        self._init_spotter()

    def _ensure_keywords_file(self, keywords_file: Path) -> None:
        """Create models/sherpa/keywords.txt with English BPE tokens for 'Hey LAX' if it does not exist yet."""
        if keywords_file.is_file():
            return
        keywords_file.parent.mkdir(parents=True, exist_ok=True)
        phoneme_line = str(
            self.config.get("wakeword", "keywords_phonemes", "▁HEY ▁L A X @Hey LAX")
        ).strip()
        keywords_file.write_text(phoneme_line + "\n", encoding="utf-8")
        self.logger.info("Created wake-word keywords file at %s (%s).", keywords_file, phoneme_line)

    def _init_spotter(self) -> None:
        if not self.enabled or sherpa_onnx is None:
            return

        model_dir: Path = self.config.resolve_path(
            self.config.get(
                "wakeword",
                "model_dir",
                "models/sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
            )
        )
        keywords_file: Path = self.config.resolve_path(
            self.config.get("wakeword", "keywords_file", "models/sherpa/keywords.txt")
        )
        self._ensure_keywords_file(keywords_file)

        encoder = model_dir / str(
            self.config.get("wakeword", "encoder_name", "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
        )
        decoder = model_dir / str(
            self.config.get("wakeword", "decoder_name", "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
        )
        joiner = model_dir / str(
            self.config.get("wakeword", "joiner_name", "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
        )
        tokens = model_dir / str(self.config.get("wakeword", "tokens_name", "tokens.txt"))

        if not (encoder.is_file() and decoder.is_file() and joiner.is_file() and tokens.is_file()):
            self.logger.warning(
                "English GigaSpeech KWS models not found in %s. Idle wake-word spotting is inactive until models are placed.",
                model_dir,
            )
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
            self.logger.info("Initialized sherpa-onnx English GigaSpeech WakeWordSpotter for '%s'.", self.phrase)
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
