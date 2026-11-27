"""Sentence-by-sentence audio playback with per-sentence completion callback, RMS loudness reporting, and instant barge-in stop."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from lax.core.config import LaxConfig

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]


class AudioPlayback:
    """Plays synthesized PCM audio chunks while computing real-time RMS loudness and reporting each completed sentence."""

    def __init__(
        self,
        config: LaxConfig,
        logger: logging.Logger,
        on_loudness: Callable[[float], None] | None = None,
        on_state_change: Callable[[bool], None] | None = None,
        on_sentence_done: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self.sample_rate: int = int(self.config.get("tts", "sample_rate", 22050))
        self.device_index: int = int(self.config.get("audio", "output_device_index", -1))
        self._on_loudness = on_loudness
        self._on_state_change = on_state_change
        self._on_sentence_done = on_sentence_done

        self._chunk_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._stop_flag = threading.Event()
        self._shutdown_flag = threading.Event()
        self._is_playing: bool = False
        self._worker = threading.Thread(target=self._playback_loop, daemon=True)
        self._worker.start()

    @property
    def is_playing(self) -> bool:
        """Return True while audio is actively playing through speakers/headphones."""
        return self._is_playing

    def enqueue_pcm(self, pcm_float32: np.ndarray) -> None:
        """Add a synthesized sentence PCM array to the playback queue."""
        if pcm_float32.size == 0:
            if self._on_sentence_done:
                self._on_sentence_done()
            return
        self._stop_flag.clear()
        try:
            self._chunk_queue.put_nowait(pcm_float32.astype(np.float32))
        except queue.Full:
            pass

    def stop_and_clear(self) -> None:
        """Immediately halt active playback and clear queued sentences (barge-in)."""
        self._stop_flag.set()
        while True:
            try:
                _ = self._chunk_queue.get_nowait()
            except queue.Empty:
                break
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Terminate playback worker thread."""
        self._shutdown_flag.set()
        self.stop_and_clear()

    def _playback_loop(self) -> None:
        step_samples = int(self.sample_rate * 0.04)  # 40ms lip-sync slices
        device = None if self.device_index < 0 else self.device_index

        while not self._shutdown_flag.is_set():
            try:
                pcm = self._chunk_queue.get(timeout=0.05)
            except queue.Empty:
                if self._is_playing:
                    self._is_playing = False
                    if self._on_loudness:
                        self._on_loudness(0.0)
                    if self._on_state_change:
                        self._on_state_change(False)
                continue

            if not self._is_playing:
                self._is_playing = True
                if self._on_state_change:
                    self._on_state_change(True)

            if sd is not None:
                try:
                    with sd.OutputStream(
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=device,
                    ) as out_stream:
                        offset = 0
                        total = pcm.shape[0]
                        while offset < total and not self._stop_flag.is_set():
                            end = min(total, offset + step_samples)
                            slice_pcm = pcm[offset:end]
                            rms = float(np.sqrt(np.mean(slice_pcm**2) + 1e-10))
                            if self._on_loudness:
                                self._on_loudness(rms)
                            out_stream.write(slice_pcm.reshape(-1, 1))
                            offset = end
                except Exception as exc:
                    self.logger.error("Playback output error: %s", exc)
            else:
                duration = pcm.shape[0] / float(self.sample_rate)
                time.sleep(min(2.0, duration))

            if self._on_loudness:
                self._on_loudness(0.0)

            # Report sentence completion so Brain matches emitted sentences vs played sentences
            if not self._stop_flag.is_set() and self._on_sentence_done:
                self._on_sentence_done()
