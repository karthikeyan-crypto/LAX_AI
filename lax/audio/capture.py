"""In-memory microphone audio capture with sounddevice (never writes raw microphone audio to disk)."""

from __future__ import annotations

import logging
import queue
from typing import Any

import numpy as np

from lax.core.config import LaxConfig

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]


class AudioCapture:
    """Streams mono 16kHz float32 audio frames into an in-memory queue without writing to disk."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("audio", "sample_rate", 16000))
        self.channels: int = int(self.config.get("audio", "channels", 1))
        frame_ms: int = int(self.config.get("audio", "frame_duration_ms", 30))
        self.blocksize: int = int(self.sample_rate * (frame_ms / 1000.0))
        self.device_index: int = int(self.config.get("audio", "input_device_index", -1))

        self.frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stream: Any = None
        self.muted: bool = False

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if status:
            self.logger.debug("sounddevice input status: %s", status)
        if self.muted:
            return
        mono = indata[:, 0].copy().astype(np.float32)
        try:
            self.frame_queue.put_nowait(mono)
        except queue.Full:
            try:
                _ = self.frame_queue.get_nowait()
                self.frame_queue.put_nowait(mono)
            except queue.Empty:
                pass

    def start(self) -> bool:
        """Start the sounddevice InputStream."""
        if sd is None:
            self.logger.warning("sounddevice library not available; microphone capture disabled.")
            return False
        if self._stream is not None:
            return True

        device = None if self.device_index < 0 else self.device_index
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                device=device,
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
            self.logger.info(
                "Microphone capture started (%d Hz, %d samples/frame).",
                self.sample_rate,
                self.blocksize,
            )
            return True
        except Exception as exc:
            self.logger.error("Failed to open microphone stream: %s", exc)
            self._stream = None
            return False

    def stop(self) -> None:
        """Stop and close the microphone stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def read_frame(self, timeout: float = 0.05) -> np.ndarray | None:
        """Pop the next float32 PCM frame from the in-memory queue."""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
