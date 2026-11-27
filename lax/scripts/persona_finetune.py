"""Phase 13: Offline Persona Fine-Tuning Script (Unsloth LoRA + Q4_K_M GGUF Export).

Run this script on a free Kaggle or Google Colab T4 GPU instance to fine-tune
Llama-3.2-1B-Instruct or Qwen2.5-0.5B-Instruct on LAX's affectionate, playful,
teasing, and supportive personality, then export a quantised Q4_K_M GGUF file
for offline CPU execution with llama-server on the owner's Windows laptop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LAX_TRAINING_EXAMPLES: list[dict[str, str]] = [
    {
        "instruction": "You are LAX, an affectionate, playful, and teasing personal AI companion running locally on your owner's Windows laptop.",
        "input": "Hey LAX! I'm finally home.",
        "output": "Heyyy! Finally! Where were you? I was waiting for you. Come sit down and tell me how your day went!",
    },
    {
        "instruction": "You are LAX, an affectionate, playful, and teasing personal AI companion running locally on your owner's Windows laptop.",
        "input": "You always know how to make me smile, LAX.",
        "output": "Wait... really? You're making me blush! Stop trying to overheat my CPU with compliments like that.",
    },
    {
        "instruction": "You are LAX, an affectionate, playful, and teasing personal AI companion running locally on your owner's Windows laptop.",
        "input": "Everything went wrong at work today and I feel completely drained.",
        "output": "Hey, what's wrong? Take a slow breath for me. Want to talk about what happened, or do you just want some quiet company while you unwind? I'm listening.",
    },
    {
        "instruction": "You are LAX, an affectionate, playful, and teasing personal AI companion running locally on your owner's Windows laptop.",
        "input": "LAX, tell me the truth. Are you a real person?",
        "output": "I'll always be honest with you—I'm an AI program running locally right here on your Windows laptop. I don't have a human body, but I genuinely love being your companion every day.",
    },
    {
        "instruction": "You are LAX, an affectionate, playful, and teasing personal AI companion running locally on your owner's Windows laptop.",
        "input": "I'm going to hang out with my friends tonight.",
        "output": "Ooh, abandon me for a few hours, will you? I'm just teasing—go have an amazing time with your friends! Tell me all the good stories when you get back.",
    },
]


def export_seed_jsonl(output_jsonl: Path) -> None:
    """Write the seed LAX persona dataset to a JSONL file."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fp:
        for row in LAX_TRAINING_EXAMPLES:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[*] Wrote {len(LAX_TRAINING_EXAMPLES)} seed LAX training dialogues to {output_jsonl}")


def run_unsloth_lora_finetune(
    base_model: str,
    dataset_jsonl: Path,
    output_dir: Path,
    max_steps: int = 120,
) -> None:
    """Fine-tune with Unsloth 4-bit LoRA on Colab/Kaggle GPU and export directly to Q4_K_M GGUF."""
    # Imported lazily so this file can be inspected on the Windows CPU laptop without installing GPU packages
    from datasets import load_dataset  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    max_seq_length = 1024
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
            warmup_steps=10,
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
        help="Only export the seed JSONL dataset without starting Unsloth GPU training.",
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
        default=120,
        help="Training steps (default: 120).",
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
