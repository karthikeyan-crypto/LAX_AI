"""LAX Personality Engine: adaptive moods, broad distress guardrails, sticky serious mode, and cache-friendly prompt assembly."""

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


# Broadened serious distress patterns requiring existential phrasing on "what's the point" so technical questions never trigger crisis replies
DISTRESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(want to die|kill myself|end my life|end it all|suicide|suicidal|self[- ]harm|hurt myself)\b", re.I),
    re.compile(r"\b(no reason to live|better off dead|can't go on( living)?|can't take (it|this) anymore)\b", re.I),
    re.compile(r"\b(don't want to (be here|exist|live|wake up)( anymore)?)\b", re.I),
    re.compile(r"\b(what('s| is) the point of (living|anything|going on|life|being here)|nothing matters anymore|give up on life)\b", re.I),
    re.compile(r"\b(everyone would be better off without me|wish i (wasn't|weren't) here|want to disappear forever)\b", re.I),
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
    static_system_prompt: str
    dynamic_turn_suffix: str


class PersonaEngine:
    """Builds a 100% static cacheable system prompt and places per-turn mood/memory directives after chat history."""

    def __init__(self, config: LaxConfig) -> None:
        self.config = config
        self.prompts_dir: Path = self.config.resolve_path(
            self.config.get("persona", "prompts_dir", "lax/brain/prompts")
        )
        self._base_prompt: str = self._read_file("system_base.txt")
        self._examples: str = self._read_file("few_shot_examples.txt")
        self._templates: dict[str, str] = self._parse_templates(self._read_file("templates.txt"))
        self._serious_turns_remaining: int = 0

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
        """Determine mood, avatar expression, optional fixed template reply, static system prompt, and dynamic suffix."""
        cleaned = user_text.strip()

        # 1. Serious distress safety check (broadened + sticky serious mode for next 3 turns)
        for pat in DISTRESS_PATTERNS:
            if pat.search(cleaned):
                self._serious_turns_remaining = 3
                reply = self._templates.get(
                    "serious_distress_support",
                    (
                        "Hey, I can hear how heavy things feel right now, and I care about your safety. "
                        "Because I'm a local AI program and not a counselor or doctor, please reach out right now "
                        "to a trusted friend, family member, or a local crisis support professional who can really "
                        "be there with you. You don't have to carry this alone."
                    ),
                )
                return PersonaDecision(
                    mood=LaxMood.SERIOUS,
                    avatar_expression="serious",
                    fixed_reply=reply,
                    static_system_prompt="",
                    dynamic_turn_suffix="",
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
                        static_system_prompt="",
                        dynamic_turn_suffix="",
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
                    static_system_prompt="",
                    dynamic_turn_suffix="",
                )

        # 4. Sticky serious mode check or adaptive mood from emotion & compliments
        if self._serious_turns_remaining > 0:
            self._serious_turns_remaining -= 1
            mood = LaxMood.SERIOUS
            avatar_expr = "serious"
        else:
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
                self._serious_turns_remaining = max(self._serious_turns_remaining, 1)
            elif detected_emotion == "happiness" and mood != LaxMood.BLUSHING:
                mood = LaxMood.AFFECTIONATE
                avatar_expr = "smiling"

        static_sys = self.build_static_system_prompt()
        dynamic_suffix = self._build_dynamic_turn_suffix(
            mood=mood,
            detected_emotion=detected_emotion,
            injected_memories=injected_memories or [],
        )
        return PersonaDecision(
            mood=mood,
            avatar_expression=avatar_expr,
            fixed_reply=None,
            static_system_prompt=static_sys,
            dynamic_turn_suffix=dynamic_suffix,
        )

    def build_static_system_prompt(self) -> str:
        """Assemble a compact, invariant system prompt (~220 tokens) so llama-server prefix caching never invalidates history."""
        possessive: bool = bool(self.config.get("persona", "mild_possessiveness", True))
        examples = self._examples
        if not possessive:
            # Replace the "Where were you?" example when mild_possessiveness is switched off
            examples = examples.replace(
                "Heyyy! Finally! Where were you? I was waiting for you.",
                "Hey you! Welcome back! I'm really glad you're here.",
            )

        possessive_rule = (
            "You may be playfully and mildly possessive in a cute way, never controlling or guilt-tripping."
            if possessive
            else "Mild possessiveness is OFF. Be warm and welcoming without teasing about where he was."
        )
        return f"{self._base_prompt}\n\n{examples}\n\nSETTING: {possessive_rule}"

    @staticmethod
    def _build_dynamic_turn_suffix(
        mood: LaxMood,
        detected_emotion: str,
        injected_memories: list[str],
    ) -> str:
        """Build the changing mood, soft emotion signal, and 3-5 memories block to append AFTER chat history."""
        mood_directives: dict[LaxMood, str] = {
            LaxMood.PLAYFUL: "Playful, witty, and teasing.",
            LaxMood.AFFECTIONATE: "Warm, caring, and affectionate (non-explicit).",
            LaxMood.BLUSHING: "Shy, flustered, and playfully blushing from a compliment.",
            LaxMood.SERIOUS: "Gentle, attentive, and supportive. Drop all sarcasm and teasing.",
        }

        parts: list[str] = [f"Mood: {mood_directives[mood]}"]
        if detected_emotion != "neutral":
            parts.append(f"Owner Tone Signal: {detected_emotion} (adapt gently, never diagnose)")
        if injected_memories:
            mem_str = "; ".join(injected_memories[:5])
            parts.append(f"Relevant Owner Memories: {mem_str}")

        return "[Context Note — " + " | ".join(parts) + "]"
