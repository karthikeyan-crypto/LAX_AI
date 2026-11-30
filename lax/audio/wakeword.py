"""Wake word detector ('Hey LAX') using sherpa-onnx English GigaSpeech KeywordSpotter and text2token BPE keyword generation."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from lax.core.config import LaxConfig

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]

LEADING_WAKE_RE = re.compile(
    r"^\s*(?:lax\s+daddys\s+home|hey\s+lax|hi\s+lax|okay\s+lax|ok\s+lax|lax)\b[\s,.!?]*",
    re.I,
)


def strip_leading_wake_phrase(transcript: str) -> str:
    """Strip the configured wake phrase or common aliases captured in the post-wake utterance so templates and confirmations match cleanly."""
    return LEADING_WAKE_RE.sub("", transcript).strip()


def generate_bpe_keywords_line(
    phrase: str,
    tokens_path: Path,
    bpe_model_path: Path,
    keywords_file: Path,
    logger: logging.Logger,
) -> bool:
    """Generate and validate the BPE keywords.txt line for 'Hey LAX' using sherpa-onnx text2token and tokens.txt."""
    if not tokens_path.is_file():
        return False

    # Parse valid token vocabulary from the model's tokens.txt (format: "<token_symbol> <token_id>")
    valid_vocab: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            valid_vocab.add(parts[0])

    clean_phrase = phrase.strip()
    upper_phrase = clean_phrase.upper()
    tag_label = clean_phrase.replace(" ", "_")

    # 1. If keywords.txt already exists, verify every BPE token before '@' exists in tokens.txt
    if keywords_file.is_file():
        existing_lines = [ln.strip() for ln in keywords_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if existing_lines:
            first_line = existing_lines[0]
            token_part = first_line.split("@", 1)[0].split(":", 1)[0].split("#", 1)[0].strip()
            toks = token_part.split()
            if toks and all(t in valid_vocab for t in toks):
                return True
            logger.warning("Existing %s contains tokens not in %s; regenerating with text2token.", keywords_file, tokens_path.name)

    keywords_file.parent.mkdir(parents=True, exist_ok=True)

    # 2. Try sherpa_onnx.text2token Python helper if available
    if sherpa_onnx is not None and hasattr(sherpa_onnx, "text2token") and bpe_model_path.is_file():
        try:
            encoded = sherpa_onnx.text2token(
                texts=[upper_phrase],
                tokens=str(tokens_path),
                tokens_type="bpe",
                bpe_model=str(bpe_model_path),
            )
            if encoded and encoded[0]:
                toks = [str(t) for t in encoded[0]]
                if all(t in valid_vocab for t in toks):
                    line_out = f"{' '.join(toks)} @{tag_label}\n"
                    keywords_file.write_text(line_out, encoding="utf-8")
                    logger.info("Generated %s via sherpa_onnx.text2token: %s", keywords_file, line_out.strip())
                    return True
        except Exception as exc:
            logger.debug("sherpa_onnx.text2token Python call notice: %s", exc)

    # 3. Try sherpa-onnx-cli text2token CLI tool
    if bpe_model_path.is_file():
        raw_path = keywords_file.with_name("keywords_raw.txt")
        try:
            raw_path.write_text(f"{upper_phrase} @{tag_label}\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    "sherpa-onnx-cli",
                    "text2token",
                    "--tokens",
                    str(tokens_path),
                    "--tokens-type",
                    "bpe",
                    "--bpe-model",
                    str(bpe_model_path),
                    str(raw_path),
                    str(keywords_file),
                ],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode == 0 and keywords_file.is_file():
                logger.info("Generated %s via sherpa-onnx-cli text2token.", keywords_file)
                return True
        except Exception as exc:
            logger.debug("sherpa-onnx-cli text2token notice: %s", exc)
        finally:
            if raw_path.is_file():
                try:
                    raw_path.unlink()
                except OSError:
                    pass

    # 4. Deterministic greedy longest-match BPE segmentation strictly against valid_vocab from tokens.txt
    word_prefix = "\u2581"  # SentencePiece '▁' word-start marker
    bpe_tokens: list[str] = []
    for word in upper_phrase.split():
        prefixed = word_prefix + word
        pos = 0
        while pos < len(prefixed):
            matched_sub: str | None = None
            for end in range(len(prefixed), pos, -1):
                candidate = prefixed[pos:end]
                if candidate in valid_vocab:
                    matched_sub = candidate
                    break
            if matched_sub is None:
                # Fallback to single character without prefix if needed
                ch = prefixed[pos]
                if ch != word_prefix and ch in valid_vocab:
                    matched_sub = ch
                else:
                    pos += 1
                    continue
            bpe_tokens.append(matched_sub)
            pos += len(matched_sub)

    if bpe_tokens and all(t in valid_vocab for t in bpe_tokens):
        line_out = f"{' '.join(bpe_tokens)} @{tag_label}\n"
        keywords_file.write_text(line_out, encoding="utf-8")
        logger.info("Generated %s validated against %s: %s", keywords_file, tokens_path.name, line_out.strip())
        return True

    return False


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
        bpe_model = model_dir / str(self.config.get("wakeword", "bpe_model_name", "bpe.model"))

        if not (encoder.is_file() and decoder.is_file() and joiner.is_file() and tokens.is_file()):
            self.logger.warning(
                "English GigaSpeech KWS models not found in %s. Idle wake-word spotting is inactive until models are placed.",
                model_dir,
            )
            return

        if not generate_bpe_keywords_line(self.phrase, tokens, bpe_model, keywords_file, self.logger):
            self.logger.error("Could not generate valid BPE tokens for '%s' from %s.", self.phrase, tokens)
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
