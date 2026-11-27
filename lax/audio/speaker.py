"""Speaker verification using sherpa-onnx SpeakerEmbeddingExtractor and cosine similarity threshold."""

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


class SpeakerVerifier:
    """Verifies that the utterance following 'Hey LAX' belongs to the enrolled owner."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.enabled: bool = bool(self.config.get("speaker", "enabled", True))
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.threshold: float = float(self.config.get("speaker", "cosine_threshold", 0.62))
        self.embedding_path: Path = self.config.resolve_path(
            self.config.get("speaker", "embedding_path", "data/speaker/owner_embedding.npy")
        )

        self._extractor: Any = None
        self._owner_embedding: np.ndarray | None = None
        self._init_extractor()
        self.reload_owner_embedding()

    def _init_extractor(self) -> None:
        if sherpa_onnx is None:
            return
        model_path: Path = self.config.resolve_path(
            self.config.get(
                "speaker",
                "model_path",
                "models/sherpa/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
            )
        )
        if not model_path.is_file():
            self.logger.info("Speaker embedding ONNX model not found at %s.", model_path)
            return

        try:
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(model_path),
                num_threads=1,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            self.logger.info("Loaded sherpa-onnx SpeakerEmbeddingExtractor (%s).", model_path.name)
        except Exception as exc:
            self.logger.warning("Failed to initialize SpeakerEmbeddingExtractor: %s", exc)
            self._extractor = None

    def reload_owner_embedding(self) -> bool:
        """Load the enrolled owner embedding vector from data/speaker/owner_embedding.npy."""
        if not self.embedding_path.is_file():
            self._owner_embedding = None
            return False
        try:
            vec = np.load(str(self.embedding_path)).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm
            self._owner_embedding = vec
            self.logger.info("Loaded owner speaker embedding (%d dims).", vec.size)
            return True
        except Exception as exc:
            self.logger.error("Failed loading owner embedding: %s", exc)
            self._owner_embedding = None
            return False

    def compute_embedding(self, pcm_samples: np.ndarray) -> np.ndarray | None:
        """Extract a normalized speaker embedding vector from 16kHz mono float32 PCM samples."""
        if pcm_samples.size < int(self.sample_rate * 0.4):
            return None

        if self._extractor is not None:
            try:
                stream = self._extractor.create_stream()
                stream.accept_waveform(self.sample_rate, pcm_samples.tolist())
                stream.input_finished()
                if self._extractor.is_ready(stream):
                    raw_emb = np.array(self._extractor.compute(stream), dtype=np.float32)
                    norm = float(np.linalg.norm(raw_emb))
                    if norm > 1e-8:
                        raw_emb /= norm
                    return raw_emb
            except Exception as exc:
                self.logger.warning("Speaker embedding extraction error: %s", exc)

        return None

    def verify_utterance(self, pcm_samples: np.ndarray) -> tuple[bool, float]:
        """Verify utterance against owner embedding using cosine similarity. Runs only after wake word or barge-in."""
        if not self.enabled:
            return True, 1.0

        if self._owner_embedding is None or self._extractor is None:
            # If enrollment hasn't been completed yet, log and permit local interaction
            self.logger.debug("Owner speaker embedding or ONNX model not enrolled yet; bypassing check.")
            return True, 1.0

        candidate = self.compute_embedding(pcm_samples)
        if candidate is None or candidate.shape != self._owner_embedding.shape:
            return False, 0.0

        cosine_sim = float(np.dot(candidate, self._owner_embedding))
        verified = cosine_sim >= self.threshold
        self.logger.info(
            "Speaker verification cosine similarity: %.3f (threshold %.3f) -> %s",
            cosine_sim,
            self.threshold,
            "VERIFIED" if verified else "REJECTED",
        )
        return verified, round(cosine_sim, 3)
