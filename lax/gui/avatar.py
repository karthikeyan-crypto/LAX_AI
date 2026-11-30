"""Animated GIF or layered-PNG avatar renderer for the LAX Tkinter GUI.

A silent animated GIF named ``lax_avatar.gif`` is preferred when present in
``lax/gui/assets/``. GIF frames are decoded one at a time to keep memory usage
low. If the GIF is absent or invalid, the original seven-layer PNG renderer is
used as a fallback.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

from PIL import Image, ImageTk

from lax.core.config import LaxConfig

REQUIRED_AVATAR_LAYERS: tuple[tuple[str, str], ...] = (
    ("body", "body.png"),
    ("eyes_open", "eyes_open.png"),
    ("eyes_closed", "eyes_closed.png"),
    ("mouth_smile", "mouth_smile.png"),
    ("mouth_open", "mouth_open.png"),
    ("mouth_neutral", "mouth_neutral.png"),
    ("blush", "blush_overlay.png"),
)


class AvatarCompositor:
    """Render a low-memory animated GIF or the original layered PNG avatar."""

    def __init__(self, config: LaxConfig, size: tuple[int, int] = (320, 380)) -> None:
        self.config = config
        self.width, self.height = size
        self.assets_dir: Path = self.config.resolve_path(
            self.config.get("gui", "assets_dir", "lax/gui/assets")
        )
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        self._gif: Image.Image | None = None
        self._gif_frame_count = 0
        self._gif_durations: list[int] = []
        self._gif_frame_index = -1
        self._gif_next_frame_at = 0.0
        self._gif_photo: ImageTk.PhotoImage | None = None
        # The GUI's avatar canvas is 320x360. Keep GIFs at that display size.
        self._gif_display_size = (320, 360)

        self._raw_layers: dict[str, Image.Image] = {}
        self._composite_cache: dict[tuple[str, str, bool], Image.Image] = {}
        self._photo_cache: dict[tuple[str, str, bool, int], ImageTk.PhotoImage] = {}
        # Prefer the user's single-file animated avatar. Fall back to the
        # existing seven-layer PNG setup if the GIF is missing or invalid.
        self.assets_available = self._load_gif() or self._load_layers()
        if self._gif is None and self.assets_available:
            self._precomposite_all()

        self.expression: str = "smiling"
        self.audio_rms: float = 0.0
        self.lipsync_threshold: float = float(self.config.get("gui", "lipsync_threshold_rms", 0.025))

        self._next_blink_at: float = time.monotonic() + 3.0
        self._blink_end_at: float = 0.0
        self._start_time: float = time.monotonic()

    def _load_gif(self) -> bool:
        """Open lax_avatar.gif and cache only its frame timings, not its pixels."""
        gif_path = self.assets_dir / "lax_avatar.gif"
        if not gif_path.is_file():
            return False

        try:
            gif = Image.open(gif_path)
            if gif.format != "GIF":
                gif.close()
                return False

            frame_count = int(getattr(gif, "n_frames", 1))
            durations: list[int] = []
            for frame_index in range(frame_count):
                gif.seek(frame_index)
                durations.append(max(40, int(gif.info.get("duration", 100))))
            gif.seek(0)

            self._gif = gif
            self._gif_frame_count = frame_count
            self._gif_durations = durations or [100]
            self._gif_frame_index = -1
            self._gif_next_frame_at = 0.0
            return True
        except Exception:
            try:
                gif.close()  # type: ignore[possibly-undefined]
            except Exception:
                pass
            self._gif = None
            return False

    def missing_layer_filenames(self) -> list[str]:
        """Return list of required PNG layer filenames missing from lax/gui/assets/."""
        return [fname for _, fname in REQUIRED_AVATAR_LAYERS if not (self.assets_dir / fname).is_file()]

    def _load_layers(self) -> bool:
        """Load owner-provided PNG layers if all 7 files exist in assets_dir."""
        if self.missing_layer_filenames():
            return False
        loaded: dict[str, Image.Image] = {}
        for key, fname in REQUIRED_AVATAR_LAYERS:
            img = Image.open(self.assets_dir / fname).convert("RGBA")
            if img.size != (self.width, self.height):
                img = img.resize((self.width, self.height), Image.Resampling.BILINEAR)
            loaded[key] = img
        self._raw_layers = loaded
        return True

    def _precomposite_all(self) -> None:
        """Pre-composite every (eyes, mouth, blush) combination in RAM so frame updates use near-zero CPU."""
        for eye_key in ("eyes_open", "eyes_closed"):
            for mouth_key in ("mouth_smile", "mouth_open", "mouth_neutral"):
                for has_blush in (False, True):
                    base = self._raw_layers["body"].copy()
                    if has_blush:
                        base.alpha_composite(self._raw_layers["blush"])
                    base.alpha_composite(self._raw_layers[eye_key])
                    base.alpha_composite(self._raw_layers[mouth_key])
                    self._composite_cache[(eye_key, mouth_key, has_blush)] = base

    def reset_expression(self) -> None:
        """Return avatar expression and audio RMS to calm idle state after speaking completes."""
        self.audio_rms = 0.0
        if self.expression != "serious":
            self.expression = "smiling"

    def _get_gif_frame(self) -> ImageTk.PhotoImage | None:
        """Decode only the current GIF frame, retaining one Tk image in memory."""
        if self._gif is None or self._gif_frame_count < 1:
            return None

        now = time.monotonic()
        if self._gif_photo is None or now >= self._gif_next_frame_at:
            self._gif_frame_index = (self._gif_frame_index + 1) % self._gif_frame_count
            self._gif.seek(self._gif_frame_index)
            frame = self._gif.convert("RGBA")
            if frame.size != self._gif_display_size:
                frame = frame.resize(self._gif_display_size, Image.Resampling.BILINEAR)
            self._gif_photo = ImageTk.PhotoImage(frame)
            delay_ms = self._gif_durations[self._gif_frame_index]
            self._gif_next_frame_at = now + (delay_ms / 1000.0)

        return self._gif_photo

    def get_current_frame(self) -> tuple[ImageTk.PhotoImage | None, int]:
        """Return the current Tk image and a vertical breathing offset."""
        if self._gif is not None:
            return self._get_gif_frame(), 0

        if not self.assets_available:
            return None, 0

        now = time.monotonic()

        # Blinking schedule
        if now >= self._next_blink_at:
            self._blink_end_at = now + 0.14
            min_ms = int(self.config.get("gui", "blink_interval_min_ms", 2600))
            max_ms = int(self.config.get("gui", "blink_interval_max_ms", 5400))
            self._next_blink_at = now + (random.randint(min_ms, max_ms) / 1000.0)

        eye_state = "eyes_closed" if now < self._blink_end_at else "eyes_open"

        # Lip-sync mouth state from playback RMS loudness
        if self.audio_rms >= self.lipsync_threshold:
            mouth_state = "mouth_open"
        elif self.expression == "serious":
            mouth_state = "mouth_neutral"
        else:
            mouth_state = "mouth_smile"

        has_blush = self.expression == "blushing"

        # Breathing vertical offset (-3 to +3 px sinusoidal)
        cycle_s = float(self.config.get("gui", "breath_cycle_ms", 3800)) / 1000.0
        phase = ((now - self._start_time) % cycle_s) / cycle_s
        y_offset = int(round(3.0 * math.sin(2.0 * math.pi * phase)))

        cache_key = (eye_state, mouth_state, has_blush, 0)
        if cache_key not in self._photo_cache:
            pil_img = self._composite_cache[(eye_state, mouth_state, has_blush)]
            self._photo_cache[cache_key] = ImageTk.PhotoImage(pil_img)

        return self._photo_cache[cache_key], y_offset
