"""Layered PNG Avatar Engine (Tkinter + Pillow) with pre-composited caching, blinking, breathing, blush, and RMS lip-sync.

Requires owner-provided/approved layered PNG files in lax/gui/assets/ (does not generate synthetic art in code).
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
    """Loads and caches owner-provided layered PNG combinations (body, eyes, mouth, blush overlay) for low-CPU Tkinter rendering."""

    def __init__(self, config: LaxConfig, size: tuple[int, int] = (320, 380)) -> None:
        self.config = config
        self.width, self.height = size
        self.assets_dir: Path = self.config.resolve_path(
            self.config.get("gui", "assets_dir", "lax/gui/assets")
        )
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        self._raw_layers: dict[str, Image.Image] = {}
        self._composite_cache: dict[tuple[str, str, bool], Image.Image] = {}
        self._photo_cache: dict[tuple[str, str, bool, int], ImageTk.PhotoImage] = {}
        self.assets_available: bool = self._load_layers()
        if self.assets_available:
            self._precomposite_all()

        self.expression: str = "smiling"  # "smiling" | "blushing" | "speaking" | "serious"
        self.audio_rms: float = 0.0
        self.lipsync_threshold: float = float(self.config.get("gui", "lipsync_threshold_rms", 0.025))

        self._next_blink_at: float = time.monotonic() + 3.0
        self._blink_end_at: float = 0.0
        self._start_time: float = time.monotonic()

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

    def get_current_frame(self) -> tuple[ImageTk.PhotoImage | None, int]:
        """Return (cached_PhotoImage_or_None, vertical_breathing_offset_px) for the current animation tick."""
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
