"""Layered PNG Avatar Engine (Tkinter + Pillow) with pre-composited caching, blinking, breathing, blush, and RMS lip-sync."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageTk

from lax.core.config import LaxConfig


class AvatarCompositor:
    """Builds and caches layered PNG combinations (body, eyes, mouth, blush overlay) for low-CPU Tkinter rendering."""

    def __init__(self, config: LaxConfig, size: tuple[int, int] = (320, 380)) -> None:
        self.config = config
        self.width, self.height = size
        self.assets_dir: Path = self.config.resolve_path(
            self.config.get("gui", "assets_dir", "lax/gui/assets")
        )
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_original_layered_pngs()

        self._raw_layers: dict[str, Image.Image] = self._load_layers()
        self._composite_cache: dict[tuple[str, str, bool], Image.Image] = {}
        self._photo_cache: dict[tuple[str, str, bool, int], ImageTk.PhotoImage] = {}
        self._precomposite_all()

        self.expression: str = "smiling"  # "smiling" | "blushing" | "speaking" | "serious"
        self.audio_rms: float = 0.0
        self.lipsync_threshold: float = float(self.config.get("gui", "lipsync_threshold_rms", 0.025))

        self._next_blink_at: float = time.monotonic() + 3.0
        self._blink_end_at: float = 0.0
        self._start_time: float = time.monotonic()

    def _ensure_original_layered_pngs(self) -> None:
        """Generate original, non-copyrighted transparent PNG layers if user art hasn't been placed in assets/ yet."""
        required = (
            "body.png",
            "eyes_open.png",
            "eyes_closed.png",
            "mouth_smile.png",
            "mouth_open.png",
            "mouth_neutral.png",
            "blush_overlay.png",
        )
        if all((self.assets_dir / name).is_file() for name in required):
            return

        w, h = self.width, self.height

        # 1. body.png (head, hair silhouette, shoulders)
        body = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(body)
        # Back hair
        d.ellipse((60, 35, 260, 290), fill=(45, 50, 75, 255))
        # Shoulders / sweater
        d.rounded_rectangle((70, 265, 250, 375), radius=45, fill=(75, 85, 135, 255))
        # Neck
        d.rectangle((142, 230, 178, 275), fill=(252, 226, 212, 255))
        # Face contour
        d.ellipse((88, 68, 232, 245), fill=(255, 232, 218, 255))
        # Front bangs
        d.chord((82, 52, 238, 165), start=185, end=355, fill=(55, 62, 92, 255))
        body.save(self.assets_dir / "body.png")

        # 2. eyes_open.png
        eyes_open = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(eyes_open)
        for cx in (126, 194):
            d.ellipse((cx - 14, 140, cx + 14, 166), fill=(255, 255, 255, 255))
            d.ellipse((cx - 9, 143, cx + 9, 165), fill=(72, 95, 168, 255))
            d.ellipse((cx - 4, 148, cx + 4, 160), fill=(24, 28, 48, 255))
            d.ellipse((cx - 7, 145, cx - 2, 150), fill=(255, 255, 255, 240))
            d.arc((cx - 16, 130, cx + 16, 145), start=190, end=350, fill=(45, 50, 75, 255), width=2)
        eyes_open.save(self.assets_dir / "eyes_open.png")

        # 3. eyes_closed.png
        eyes_closed = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(eyes_closed)
        for cx in (126, 194):
            d.arc((cx - 14, 148, cx + 14, 164), start=10, end=170, fill=(45, 50, 75, 255), width=3)
        eyes_closed.save(self.assets_dir / "eyes_closed.png")

        # 4. mouth_smile.png
        mouth_smile = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(mouth_smile)
        d.arc((142, 194, 178, 214), start=10, end=170, fill=(195, 95, 105, 255), width=3)
        mouth_smile.save(self.assets_dir / "mouth_smile.png")

        # 5. mouth_open.png (speaking lip-sync)
        mouth_open = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(mouth_open)
        d.ellipse((146, 196, 174, 218), fill=(185, 78, 92, 255), outline=(135, 52, 65, 255), width=2)
        mouth_open.save(self.assets_dir / "mouth_open.png")

        # 6. mouth_neutral.png
        mouth_neutral = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(mouth_neutral)
        d.line((146, 205, 174, 205), fill=(185, 95, 105, 255), width=2)
        mouth_neutral.save(self.assets_dir / "mouth_neutral.png")

        # 7. blush_overlay.png
        blush = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(blush)
        d.ellipse((98, 168, 134, 188), fill=(255, 120, 145, 115))
        d.ellipse((186, 168, 222, 188), fill=(255, 120, 145, 115))
        blush.save(self.assets_dir / "blush_overlay.png")

    def _load_layers(self) -> dict[str, Image.Image]:
        names = {
            "body": "body.png",
            "eyes_open": "eyes_open.png",
            "eyes_closed": "eyes_closed.png",
            "mouth_smile": "mouth_smile.png",
            "mouth_open": "mouth_open.png",
            "mouth_neutral": "mouth_neutral.png",
            "blush": "blush_overlay.png",
        }
        loaded: dict[str, Image.Image] = {}
        for key, fname in names.items():
            img = Image.open(self.assets_dir / fname).convert("RGBA")
            if img.size != (self.width, self.height):
                img = img.resize((self.width, self.height), Image.Resampling.BILINEAR)
            loaded[key] = img
        return loaded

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

    def get_current_frame(self) -> tuple[ImageTk.PhotoImage, int]:
        """Return (cached_PhotoImage, vertical_breathing_offset_px) for the current animation tick."""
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
