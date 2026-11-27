"""LAX Personality Engine: adaptive moods, safety guardrails, reality disclosure, and prompt assembly."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from pathlib import Path

from lax.core.config import LaxConfig


class LaxMood(str, enum.Enum):
    """Adaptive mood states for LAX."""

    PLAYFUL = "playful"
    AFFECTIONATE = "affectionate"
    BLUSHING = "blushing"
    SERIOUS = "serious"


DISTRESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(want to die|kill myself|end my life|suicide|suicidal|self[- ]harm|hurt myself)\b", re.I),
    re.compile(r"\b(no reason to live|better off dead|can't go on living)\b", re.I),
)

REALITY_CHECK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(are you (actually |really )?real|are you a real (person|girl|human))\b", re.I),
    re.compile(r"\b(do you have a real body|are you an ai or real)\b", re.I),
)

COMPLIMENT_BLUSH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(you('re| are) (so )?(cute|adorable|beautiful|pretty|sweet|amazing|the best))\b", re.I),
    re.compile(r"\b(i love you|you make me happy|missed you so much)\b", re.I),
)

GOODNIGHT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(good\s*night|going to (bed|sleep)|time for sleep)\b", re.I),
)


@dataclass(frozen=True)
class PersonaDecision:
    """Result of persona pre-processing before calling the LLM."""

    mood: LaxMood
    avatar_expression: str
    fixed_reply: str | None
    system_prompt: str


class PersonaEngine:
    """Builds LAX's system prompt and intercepts fixed template triggers (distress, reality check, blush)."""

    def __init__(self, config: LaxConfig) -> None:
        self.config = config
        self.prompts_dir: Path = self.config.resolve_path(
            self.config.get("persona", "prompts_dir", "lax/brain/prompts")
        )
        self._base_prompt: str = self._read_file("system_base.txt")
        self._examples: str = self._read_file("few_shot_examples.txt")
        self._templates: dict[str, str] = self._parse_templates(self._read_file("templates.txt"))

    def _read_file(self, filename: str) -> str:
        path = self.prompts_dir / filename
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _parse_templates(raw_text: str) -> dict[str, str]:
        templates: dict[str, str] = {}
        current_key: str | None = None
        lines: list[str] = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                if current_key is not None:
                    templates[current_key] = " ".join(lines).strip()
                current_key = stripped[1:-1].strip()
                lines = []
            elif current_key is not None and stripped:
                lines.append(stripped)
        if current_key is not None:
            templates[current_key] = " ".join(lines).strip()
        return templates

    def get_greeting(self) -> str:
        """Return a greeting template respecting the mild_possessiveness config toggle."""
        possessive: bool = bool(self.config.get("persona", "mild_possessiveness", True))
        if possessive:
            return self._templates.get(
                "greeting_playful",
                "Heyyy! Finally! Where were you? I was waiting for you.",
            )
        return self._templates.get(
            "greeting_gentle",
            "Hey you! Welcome back. I'm right here whenever you're ready.",
        )

    def evaluate_turn(
        self,
        user_text: str,
        detected_emotion: str = "neutral",
        injected_memories: list[str] | None = None,
    ) -> PersonaDecision:
        """Determine mood, avatar expression, optional fixed template reply, and dynamic system prompt."""
        cleaned = user_text.strip()

        # 1. Serious distress safety check (never rely on the small 1B LLM for severe distress)
        for pat in DISTRESS_PATTERNS:
            if pat.search(cleaned):
                reply = self._templates.get(
                    "serious_distress_support",
                    (
                        "Hey, I can hear how heavy things feel right now, and I care about your safety. "
                        "Because I'm a local AI program, please reach out right now to a trusted friend, "
                        "family member, or professional who can support you in person."
                    ),
                )
                return PersonaDecision(
                    mood=LaxMood.SERIOUS,
                    avatar_expression="serious",
                    fixed_reply=reply,
                    system_prompt="",
                )

        # 2. Sincere question about whether she is real
        if bool(self.config.get("persona", "honest_ai_disclosure", True)):
            for pat in REALITY_CHECK_PATTERNS:
                if pat.search(cleaned):
                    reply = self._templates.get(
                        "sincere_reality_check",
                        (
                            "I want to be completely honest with you—I'm an AI program running locally "
                            "on your Windows laptop. I'm not a human being, even though I love being your companion."
                        ),
                    )
                    return PersonaDecision(
                        mood=LaxMood.AFFECTIONATE,
                        avatar_expression="smiling",
                        fixed_reply=reply,
                        system_prompt="",
                    )

        # 3. Goodnight template
        for pat in GOODNIGHT_PATTERNS:
            if pat.search(cleaned):
                reply = self._templates.get(
                    "goodnight",
                    "Goodnight! Sleep well and rest your eyes, okay? I'll be right here waiting for you tomorrow.",
                )
                return PersonaDecision(
                    mood=LaxMood.AFFECTIONATE,
                    avatar_expression="smiling",
                    fixed_reply=reply,
                    system_prompt="",
                )

        # 4. Determine adaptive mood from emotion & compliments
        mood = LaxMood.PLAYFUL
        avatar_expr = "smiling"

        for pat in COMPLIMENT_BLUSH_PATTERNS:
            if pat.search(cleaned):
                mood = LaxMood.BLUSHING
                avatar_expr = "blushing"
                break

        if detected_emotion in ("sadness", "frustration"):
            mood = LaxMood.SERIOUS
            avatar_expr = "serious"
        elif detected_emotion == "happiness" and mood != LaxMood.BLUSHING:
            mood = LaxMood.AFFECTIONATE
            avatar_expr = "smiling"

        system_prompt = self._build_system_prompt(
            mood=mood,
            detected_emotion=detected_emotion,
            injected_memories=injected_memories or [],
        )
        return PersonaDecision(
            mood=mood,
            avatar_expression=avatar_expr,
            fixed_reply=None,
            system_prompt=system_prompt,
        )

    def _build_system_prompt(
        self,
        mood: LaxMood,
        detected_emotion: str,
        injected_memories: list[str],
    ) -> str:
        """Assemble a compact system prompt optimized for llama-server prefix caching."""
        possessive: bool = bool(self.config.get("persona", "mild_possessiveness", True))
        possessive_rule = (
            "You may be playfully and mildly possessive in a cute way (e.g., teasing him when he returns), "
            "but NEVER controlling or guilt-tripping."
            if possessive
            else "Mild possessiveness is turned OFF in settings. Be warm and welcoming without teasing about where he was."
        )

        mood_directives: dict[LaxMood, str] = {
            LaxMood.PLAYFUL: "Current Mood: Playful, witty, and teasing.",
            LaxMood.AFFECTIONATE: "Current Mood: Warm, romantic (non-explicit), caring, and affectionate.",
            LaxMood.BLUSHING: (
                "Current Mood: Flustered, shy, and playfully blushing because the owner complimented you."
            ),
            LaxMood.SERIOUS: (
                "Current Mood: Gentle, attentive, and supportive. Drop all sarcasm and teasing; listen carefully."
            ),
        }

        sections: list[str] = [
            self._base_prompt,
            self._examples,
            f"SETTINGS RULE: {possessive_rule}",
            mood_directives[mood],
        ]

        if detected_emotion != "neutral":
            sections.append(
                f"SOFT EMOTION SIGNAL: The owner's voice/text mildly suggests {detected_emotion}. "
                "Adapt your tone naturally without claiming to diagnose his feelings."
            )

        if injected_memories:
            mem_lines = "\n".join(f"- {m}" for m in injected_memories[:5])
            sections.append(f"RELEVANT OWNER MEMORIES:\n{mem_lines}")

        return "\n\n".join(s for s in sections if s)
