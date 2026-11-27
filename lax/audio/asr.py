"""Streaming Automatic Speech Recognition (ASR) using sherpa-onnx int8 Zipformer transducer with partial text emission."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]


class StreamingAsr:
    """Transcribes owner speech in streaming chunks using sherpa-onnx OnlineRecognizer, emitting live partial transcripts."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.chunk_ms: int = int(self.config.get("asr", "chunk_ms", 160))
        self._recognizer: Any = None
        self._init_recognizer()

    def _init_recognizer(self) -> None:
        if sherpa_onnx is None:
            self.logger.info("sherpa_onnx not installed; voice ASR disabled.")
            return

        model_dir: Path = self.config.resolve_path(
            self.config.get("asr", "model_dir", "models/sherpa/streaming-zipformer-en-20M")
        )
        encoder = model_dir / str(self.config.get("asr", "encoder_name", "encoder-epoch-99-avg-1.int8.onnx"))
        decoder = model_dir / str(self.config.get("asr", "decoder_name", "decoder-epoch-99-avg-1.int8.onnx"))
        joiner = model_dir / str(self.config.get("asr", "joiner_name", "joiner-epoch-99-avg-1.int8.onnx"))
        tokens = model_dir / str(self.config.get("asr", "tokens_name", "tokens.txt"))

        if not (encoder.is_file() and decoder.is_file() and joiner.is_file() and tokens.is_file()):
            self.logger.info("sherpa-onnx ASR int8 ONNX files not yet downloaded at %s.", model_dir)
            return

        try:
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=int(self.config.get("asr", "num_threads", 2)),
                sample_rate=self.sample_rate,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self.logger.info("Initialized sherpa-onnx int8 StreamingAsr from %s.", model_dir.name)
        except Exception as exc:
            self.logger.error("Failed to initialize sherpa-onnx OnlineRecognizer: %s", exc)
            self._recognizer = None

    @property
    def is_available(self) -> bool:
        """Return True if the sherpa-onnx OnlineRecognizer is loaded."""
        return self._recognizer is not None

    def transcribe_utterance(
        self,
        pcm_samples: np.ndarray,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        """Stream PCM in chunks through OnlineRecognizer, emitting ASR_PARTIAL_TEXT callbacks before final result."""
        if not self.is_available or pcm_samples.size == 0:
            return ""

        try:
            stream = self._recognizer.create_stream()
            step = max(800, int(self.sample_rate * (self.chunk_ms / 1000.0)))
            last_partial = ""

            for offset in range(0, pcm_samples.shape[0], step):
                chunk = pcm_samples[offset : offset + step]
                stream.accept_waveform(self.sample_rate, chunk.tolist())
                while self._recognizer.is_ready(stream):
                    self._recognizer.decode_stream(stream)
                partial = self._recognizer.get_result(stream).strip()
                if partial and partial != last_partial:
                    last_partial = partial
                    if on_partial is not None:
                        on_partial(partial)

            tail_padding = np.zeros(int(self.sample_rate * 0.35), dtype=np.float32)
            stream.accept_waveform(self.sample_rate, tail_padding.tolist())
            stream.input_finished()

            while self._recognizer.is_ready(stream):
                self._recognizer.decode_stream(stream)

            return self._recognizer.get_result(stream).strip()
        except Exception as exc:
            self.logger.error("ASR transcription failed: %s", exc)
            return ""
