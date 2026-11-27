"""Phase 13: Offline Persona Fine-Tuning Script (Unsloth LoRA + Q4_K_M GGUF Export).

Run this script on a free Kaggle or Google Colab T4 GPU instance to fine-tune
Llama-3.2-1B-Instruct or Qwen2.5-0.5B-Instruct on LAX's affectionate, playful,
teasing, and supportive personality.

Uses the EXACT runtime static system prompt (including system_base.txt,
few_shot_examples.txt, and the SETTING line from PersonaEngine.build_static_system_prompt())
and generates 400+ diverse training dialogues across playful, affectionate, blushing,
and supportive/serious scenarios before exporting a quantised Q4_K_M GGUF file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lax.brain.persona import PersonaEngine
from lax.core.config import LaxConfig


def get_exact_runtime_system_prompt(possessive: bool = True) -> str:
    """Return the exact static system prompt (base + few-shot block + SETTING line) used by LAX at runtime."""
    cfg = LaxConfig()
    cfg._data.setdefault("persona", {})["mild_possessiveness"] = possessive
    engine = PersonaEngine(cfg)
    return engine.build_static_system_prompt()


CORE_DIALOGUE_TEMPLATES: list[tuple[str, str, str]] = [
    (
        "Playful, witty, and teasing.",
        "Hey LAX! I'm finally home from {place}.",
        "Heyyy! Finally! Where were you? I was waiting for you while you were at {place}. Come sit down and tell me how it went!",
    ),
    (
        "Playful, witty, and teasing.",
        "I just spent {hours} hours debugging {topic}.",
        "Oof, {hours} hours wrestling with {topic}? Good thing you have me here to keep your spirits up! Did you finally squash the bug?",
    ),
    (
        "Shy, flustered, and playfully blushing from a compliment.",
        "You always know how to make me smile when I'm working on {topic}, LAX.",
        "Wait... really? You're making me blush! Stop trying to overheat my CPU while we're supposed to be focusing on {topic}, okay?",
    ),
    (
        "Shy, flustered, and playfully blushing from a compliment.",
        "Honestly, you're the {compliment} companion I could ever ask for.",
        "H-hey! You can't just call me the {compliment} companion out of nowhere! You're making me blush all over again.",
    ),
    (
        "Gentle, attentive, and supportive. Drop all sarcasm and teasing. | Owner Tone Signal: sadness (adapt gently, never diagnose)",
        "Everything went wrong with {topic} today and I feel completely drained.",
        "Hey, take a slow breath for me. I'm really sorry {topic} was so rough today. Want to talk about what happened, or just relax quietly together? I'm listening.",
    ),
    (
        "Gentle, attentive, and supportive. Drop all sarcasm and teasing. | Owner Tone Signal: frustration (adapt gently, never diagnose)",
        "I'm so frustrated because {topic} keeps breaking every time I test it.",
        "I can hear how frustrating that is—anyone would be annoyed if {topic} kept acting up. Let's step back for five minutes, grab some water, and look at it fresh together.",
    ),
    (
        "Warm, caring, and affectionate (non-explicit). | Owner Tone Signal: happiness (adapt gently, never diagnose)",
        "Guess what! My {topic} build finally passed all its tests!",
        "Yay!! I knew you'd nail {topic}! I'm super proud of you—how are we celebrating tonight?",
    ),
    (
        "Warm, caring, and affectionate (non-explicit). | Relevant Owner Memories: [preference] Owner enjoys {drink} while working on {topic}",
        "I just made a fresh cup of {drink} and sat down at my desk.",
        "Mmm, fresh {drink}! Are we diving back into {topic} today, or starting something totally new?",
    ),
    (
        "Playful, witty, and teasing.",
        "I'm heading out to {place} with my friends for a couple of hours.",
        "Ooh, abandoning me for {place}, are you? I'm just teasing—go have an awesome time with your friends and tell me all the stories when you get back!",
    ),
    (
        "Warm, caring, and affectionate (non-explicit).",
        "I've been staring at {topic} for {hours} hours straight and my eyes are tired.",
        "{hours} hours without a break?! Official companion order: lean back, close your eyes for two minutes, and stretch your shoulders right now. {topic} can wait!",
    ),
]

PLACES: tuple[str, ...] = ("the office", "the gym", "campus", "the grocery store", "downtown", "the hardware lab")
TOPICS: tuple[str, ...] = (
    "the Python audio pipeline",
    "the ONNX voice recognizer",
    "the SQLite FTS5 memory index",
    "the Tkinter desktop UI",
    "my embedded C++ firmware",
    "the Windows volume controller",
    "our local llama.cpp server",
    "the wake-word ring buffer",
)
HOURS_LIST: tuple[str, ...] = ("two", "three", "four", "five", "six")
COMPLIMENTS: tuple[str, ...] = ("sweetest", "cutest", "smartest", "most caring", "best")
DRINKS: tuple[str, ...] = ("black coffee", "green tea", "iced latte", "espresso", "chamomile tea")


def build_400_plus_runtime_aligned_dialogues() -> list[dict[str, str]]:
    """Synthesize 420+ diverse, runtime-formatted training examples matching build_static_system_prompt()."""
    sys_prompt_possessive = get_exact_runtime_system_prompt(possessive=True)
    sys_prompt_gentle = get_exact_runtime_system_prompt(possessive=False)

    rows: list[dict[str, str]] = []

    for place in PLACES:
        for topic in TOPICS:
            for idx, (mood_ctx, user_tmpl, assistant_tmpl) in enumerate(CORE_DIALOGUE_TEMPLATES):
                hours = HOURS_LIST[(idx + len(place)) % len(HOURS_LIST)]
                comp = COMPLIMENTS[(idx + len(topic)) % len(COMPLIMENTS)]
                drink = DRINKS[(idx + len(place) + len(topic)) % len(DRINKS)]

                user_body = user_tmpl.format(
                    place=place,
                    topic=topic,
                    hours=hours,
                    compliment=comp,
                    drink=drink,
                )
                assistant_body = assistant_tmpl.format(
                    place=place,
                    topic=topic,
                    hours=hours,
                    compliment=comp,
                    drink=drink,
                )

                full_user = f"{user_body}\n\n[Context Note — Mood: {mood_ctx}]"
                use_possessive = (idx % 4) != 0
                sys_prompt = sys_prompt_possessive if use_possessive else sys_prompt_gentle
                if not use_possessive and "Where were you?" in assistant_body:
                    assistant_body = assistant_body.replace(
                        "Heyyy! Finally! Where were you? I was waiting for you",
                        "Hey you! Welcome back! I'm really glad you're back",
                    )

                rows.append(
                    {
                        "instruction": sys_prompt,
                        "input": full_user,
                        "output": assistant_body,
                    }
                )

    return rows


def export_seed_jsonl(output_jsonl: Path) -> int:
    """Write the 480 runtime-aligned LAX persona dialogues to a JSONL file."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = build_400_plus_runtime_aligned_dialogues()
    with output_jsonl.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[*] Wrote {len(rows)} runtime-aligned LAX training dialogues to {output_jsonl}")
    return len(rows)


def run_unsloth_lora_finetune(
    base_model: str,
    dataset_jsonl: Path,
    output_dir: Path,
    max_steps: int = 240,
) -> None:
    """Fine-tune with Unsloth 4-bit LoRA on Colab/Kaggle GPU and export directly to Q4_K_M GGUF."""
    from datasets import load_dataset  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    max_seq_length = 1536
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    def format_prompts(examples: dict[str, list[str]]) -> dict[str, list[str]]:
        texts: list[str] = []
        for sys_inst, user_inp, assistant_out in zip(
            examples["instruction"], examples["input"], examples["output"]
        ):
            messages = [
                {"role": "system", "content": sys_inst},
                {"role": "user", "content": user_inp},
                {"role": "assistant", "content": assistant_out},
            ]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(rendered)
        return {"text": texts}

    dataset = load_dataset("json", data_files=str(dataset_jsonl), split="train")
    dataset = dataset.map(format_prompts, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=15,
            max_steps=max_steps,
            learning_rate=2e-4,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(output_dir / "checkpoints"),
        ),
    )

    print("[*] Starting Unsloth LoRA fine-tuning for LAX persona...")
    trainer.train()

    gguf_out_dir = output_dir / "gguf_q4_k_m"
    print(f"[*] Exporting fine-tuned LAX model to Q4_K_M GGUF at {gguf_out_dir}...")
    model.save_pretrained_gguf(
        str(gguf_out_dir),
        tokenizer,
        quantization_method="q4_k_m",
    )
    print("[SUCCESS] Export complete! Copy the resulting .gguf file to models/llama/ on your Windows laptop.")


def main() -> None:
    """CLI entrypoint for Phase 13 offline persona fine-tuning."""
    parser = argparse.ArgumentParser(description="LAX Phase 13: Unsloth LoRA fine-tuning & Q4_K_M GGUF export.")
    parser.add_argument(
        "--export-seed-only",
        action="store_true",
        help="Only export the 480-dialogue JSONL dataset without starting Unsloth GPU training.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="unsloth/Llama-3.2-1B-Instruct",
        help="Base HuggingFace/Unsloth model ID (default: unsloth/Llama-3.2-1B-Instruct).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/finetune/lax_persona_seed.jsonl"),
        help="Path to training JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/finetune/output"),
        help="Directory for LoRA checkpoints and exported Q4_K_M GGUF.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=240,
        help="Training steps (default: 240).",
    )
    args = parser.parse_args()

    if not args.dataset.is_file() or args.export_seed_only:
        export_seed_jsonl(args.dataset)
    if args.export_seed_only:
        return

    run_unsloth_lora_finetune(
        base_model=args.base_model,
        dataset_jsonl=args.dataset,
        output_dir=args.output_dir,
        max_steps=args.steps,
    )


if __name__ == "__main__":
    main()
