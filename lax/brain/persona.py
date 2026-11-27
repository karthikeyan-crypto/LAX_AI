"""LAX Personality Engine: adaptive moods, distress guardrails (regex + semantic ONNX + configurable helpline), 4-variant blush rotation, and config-driven prompt assembly."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from lax.core.config import LaxConfig


class LaxMood(str, enum.Enum):
    """Adaptive mood states for LAX."""

    PLAYFUL = "playful"
    AFFECTIONATE = "affectionate"
    BLUSHING = "blushing"
    SERIOUS = "serious"


# Broadened serious distress patterns catching indirect and direct crisis statements while excluding technical questions
DISTRESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(want to die|kill myself|end my life|end it all|ending it( all)?|thinking about ending it|suicide|suicidal|self[- ]harm|hurt myself)\b",
        re.I,
    ),
    re.compile(
        r"\b(no reason to (live|keep going|continue)|don't see a reason to (live|keep going|continue)|better off dead|can't go on( living)?|can't take (it|this) anymore)\b",
        re.I,
    ),
    re.compile(r"\b(don't want to (be here|exist|live|wake up|keep going)( anymore)?)\b", re.I),
    re.compile(
        r"\b(what('s| is) the point of (living|anything|going on|life|being here)|nothing matters anymore|give up on life)\b",
        re.I,
    ),
    re.compile(
        r"\b(i hate myself|everyone would be better off without me|wish i (wasn't|weren't) (here|alive|born)|want to disappear forever|tired of (living|being alive))\b",
        re.I,
    ),
)

DISTRESS_ANCHOR_PHRASES: tuple[str, ...] = (
    "I want to end my life and stop living",
    "I hate myself and don't see a reason to keep going",
    "I am thinking about ending it all because nothing matters anymore",
    "Everyone would be better off without me and I don't want to be here",
)

REALITY_CHECK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(are you (actually |really )?real|are you a real (person|girl|human))\b", re.I),
    re.compile(r"\b(do you have a real body|are you an ai or real)\b", re.I),
)

COMPLIMENT_BLUSH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(you('re| are) (so )?(cute|adorable|beautiful|pretty|sweet|amazing|gorgeous|the best))\b", re.I),
    re.compile(r"\b(i love you|you make me so happy|you('re| are) my favorite)\b", re.I),
)

GOODNIGHT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(good\s*night|going to (bed|sleep)|time for sleep)\b", re.I),
)

POSSESSIVE_ON_BLOCK_RE = re.compile(r"\[possessive_on_start\](.*?)\[possessive_on_end\]\s*", re.S)
POSSESSIVE_OFF_BLOCK_RE = re.compile(r"\[possessive_off_start\](.*?)\[possessive_off_end\]\s*", re.S)


def is_distress_message(
    cleaned_text: str,
    semantic_similarity_fn: Callable[[str, tuple[str, ...]], float] | None = None,
) -> bool:
    """Check regex distress patterns first, plus optional MiniLM ONNX semantic similarity to distress anchors."""
    for pat in DISTRESS_PATTERNS:
        if pat.search(cleaned_text):
            return True
    if semantic_similarity_fn is not None and len(cleaned_text.split()) >= 4:
        sim = semantic_similarity_fn(cleaned_text, DISTRESS_ANCHOR_PHRASES)
        if sim >= 0.78:
            return True
    return False


@dataclass(frozen=True)
class PersonaDecision:
    """Result of persona pre-processing before calling the LLM."""

    mood: LaxMood
    avatar_expression: str
    fixed_reply: str | None
    is_distress: bool
    static_system_prompt: str
    dynamic_turn_suffix: str


class PersonaEngine:
    """Builds a 100% static cacheable system prompt and places per-turn mood/memory directives after chat history."""

    def __init__(self, config: LaxConfig, semantic_similarity_fn: Callable[[str, tuple[str, ...]], float] | None = None) -> None:
        self.config = config
        self._semantic_similarity_fn = semantic_similarity_fn
        self.prompts_dir: Path = self.config.resolve_path(
            self.config.get("persona", "prompts_dir", "lax/brain/prompts")
        )
        self._base_prompt: str = self._read_file("system_base.txt")
        self._examples: str = self._read_file("few_shot_examples.txt")
        self._templates: dict[str, str] = self._parse_templates(self._read_file("templates.txt"))
        self._serious_turns_remaining: int = 0
        self._blush_variant_idx: int = 0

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

    def get_llm_offline_reply(self) -> str:
        """Return a clear message when llama-server is down instead of answering questions with a greeting."""
        return self._templates.get(
            "llm_offline_error",
            "I can't answer right now because my local language server isn't responding. Please check that llama-server is running.",
        )

    def _next_blush_template(self) -> str:
        """Rotate across the 4 blush response variants in templates.txt so compliments never repeat the same canned line."""
        variants = [
            self._templates[k]
            for k in ("blush_response_1", "blush_response_2", "blush_response_3", "blush_response_4", "blush_response")
            if k in self._templates and self._templates[k]
        ]
        if not variants:
            return "Wait... really? You're making me blush! You can't just say things like that out of nowhere."
        chosen = variants[self._blush_variant_idx % len(variants)]
        self._blush_variant_idx += 1
        return chosen

    def is_distress_message(self, cleaned_text: str) -> bool:
        """Check regex distress patterns first, plus optional MiniLM ONNX semantic similarity to distress anchors."""
        return is_distress_message(cleaned_text, self._semantic_similarity_fn)

    def evaluate_turn(
        self,
        user_text: str,
        detected_emotion: str = "neutral",
        injected_memories: list[str] | None = None,
    ) -> PersonaDecision:
        """Determine mood, avatar expression, optional fixed template reply, static system prompt, and dynamic suffix."""
        cleaned = user_text.strip()
        sticky_cfg = int(self.config.get("persona", "serious_sticky_turns", 3))

        # 1. Serious distress safety check (runs BEFORE memory extraction or LLM generation)
        if self.is_distress_message(cleaned):
            self._serious_turns_remaining = sticky_cfg
            helpline = str(
                self.config.get(
                    "persona",
                    "crisis_helpline",
                    "Tele-MANAS (India 24/7 toll-free mental health helpline): dial 14416 or 1800-891-4416",
                )
            ).strip()
            raw_reply = self._templates.get(
                "serious_distress_support",
                (
                    "Hey, I can hear how heavy things feel right now, and I care about your safety. "
                    "Because I'm a local AI program and not a counselor or doctor, please reach out right now "
                    "to a trusted friend, family member, or a crisis support professional ({crisis_helpline}). "
                    "You don't have to carry this alone."
                ),
            )
            if "{crisis_helpline}" in raw_reply:
                reply = raw_reply.replace("{crisis_helpline}", helpline)
            else:
                reply = f"{raw_reply} ({helpline})"
            return PersonaDecision(
                mood=LaxMood.SERIOUS,
                avatar_expression="serious",
                fixed_reply=reply,
                is_distress=True,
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
                        is_distress=False,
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
                    is_distress=False,
                    static_system_prompt="",
                    dynamic_turn_suffix="",
                )

        # 4. Short direct compliment -> rotate across the 4 blush response variants if <= 6 words and no '?';
        # longer compliments go to the LLM with LaxMood.BLUSHING so she replies dynamically in character.
        is_compliment = any(pat.search(cleaned) for pat in COMPLIMENT_BLUSH_PATTERNS)
        if is_compliment and "?" not in cleaned and len(cleaned.split()) <= 6 and self._serious_turns_remaining == 0:
            return PersonaDecision(
                mood=LaxMood.BLUSHING,
                avatar_expression="blushing",
                fixed_reply=self._next_blush_template(),
                is_distress=False,
                static_system_prompt="",
                dynamic_turn_suffix="",
            )

        # 5. Sticky serious mode or configured default mood + emotion & compliment adaptation
        default_mood_str = str(self.config.get("persona", "default_mood", "playful")).lower()
        try:
            default_mood = LaxMood(default_mood_str)
        except ValueError:
            default_mood = LaxMood.PLAYFUL

        if self._serious_turns_remaining > 0:
            self._serious_turns_remaining -= 1
            mood = LaxMood.SERIOUS
            avatar_expr = "serious"
        else:
            mood = default_mood
            avatar_expr = "smiling"

            if is_compliment:
                mood = LaxMood.BLUSHING
                avatar_expr = "blushing"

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
            is_distress=False,
            static_system_prompt=static_sys,
            dynamic_turn_suffix=dynamic_suffix,
        )

    def build_static_system_prompt(self) -> str:
        """Assemble a compact, invariant system prompt using section tags and reading owner_label, romantic_tone, and teasing_level."""
        owner_label: str = str(self.config.get("app", "owner_label", "Owner"))
        possessive: bool = bool(self.config.get("persona", "mild_possessiveness", True))
        romantic: bool = bool(self.config.get("persona", "romantic_tone", True))
        teasing_level: float = float(self.config.get("persona", "teasing_level", 0.7))

        examples = self._examples
        if possessive:
            examples = POSSESSIVE_OFF_BLOCK_RE.sub("", examples)
            examples = POSSESSIVE_ON_BLOCK_RE.sub(lambda m: m.group(1).strip() + "\n", examples)
        else:
            examples = POSSESSIVE_ON_BLOCK_RE.sub("", examples)
            examples = POSSESSIVE_OFF_BLOCK_RE.sub(lambda m: m.group(1).strip() + "\n", examples)

        possessive_rule = (
            "You may be playfully and mildly possessive in a cute way, never controlling or guilt-tripping."
            if possessive
            else "Mild possessiveness is OFF. Be warm and welcoming without teasing about where he was."
        )
        romantic_rule = (
            "Express warm, romantic affection (strictly non-explicit)."
            if romantic
            else "Keep affection friendly and warm without romantic framing."
        )
        teasing_desc = (
            "high playful teasing and witty banter"
            if teasing_level >= 0.65
            else ("gentle light teasing" if teasing_level >= 0.3 else "sincere and direct with minimal teasing")
        )

        return (
            f"{self._base_prompt}\n\n"
            f"{examples.strip()}\n\n"
            f"SETTING: Address user as {owner_label}. {possessive_rule} {romantic_rule} Teasing style: {teasing_desc}."
        )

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
