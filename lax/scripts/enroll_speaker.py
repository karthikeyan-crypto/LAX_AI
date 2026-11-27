"""Phase 9: Speaker Enrollment Script for LAX.

Records 5 to 10 phrases from the owner's microphone (adaptive duration up to 6.5s or
until ENTER/silence so longer sentences are never truncated), trims leading/trailing
silence, extracts speaker embeddings using sherpa-onnx (wespeaker_en_voxceleb_CAM++.onnx),
averages and L2-normalizes them, prints raw self-similarity scores without guessing a
threshold without impostor data, saves data/speaker/owner_embedding.npy, and immediately
deletes all temporary enrollment audio files per Section 1 privacy rules.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import wave
from pathlib import Path

import numpy as np

from lax.audio.speaker import SpeakerVerifier, trim_silence_pcm
from lax.core.config import LaxConfig
from lax.core.logging import setup_logger

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore[assignment]

ENROLLMENT_PHRASES: list[str] = [
    "Hey LAX, good morning! Are you ready to start the day with me?",
    "Hey LAX, please remember that I prefer working in a quiet room.",
    "Hey LAX, what is the current memory usage on my Windows laptop?",
    "Hey LAX, turn the speaker volume down to fifty percent please.",
    "Hey LAX, open my coding workspace and search for my latest Python script.",
    "Hey LAX, I had a long day today and just want to relax and talk.",
    "Hey LAX, thank you for always listening and keeping track of my projects.",
    "Hey LAX, remind me to take a break and stretch my shoulders in an hour.",
    "Hey LAX, tell me something playful to cheer me up right now.",
    "Hey LAX, goodnight and sleep well, I will talk to you tomorrow morning.",
]


def record_phrase_to_temp_wav(
    temp_wav: Path,
    phrase_text: str,
    base_duration_s: float = 5.5,
    sample_rate: int = 16000,
    trim_rms: float = 0.018,
) -> np.ndarray:
    """Record a single enrollment phrase with duration scaled to word count so longer phrases are never clipped."""
    if sd is None:
        raise RuntimeError("sounddevice is required for microphone speaker enrollment.")

    word_count = len(phrase_text.split())
    duration_s = max(base_duration_s, round(1.8 + word_count * 0.36, 1))
    num_samples = int(duration_s * sample_rate)

    print(f"Recording for up to {duration_s:.1f} seconds... Speak naturally now!")
    recording = sd.rec(num_samples, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    mono = recording[:, 0].copy().astype(np.float32)
    trimmed = trim_silence_pcm(mono, sample_rate=sample_rate, rms_threshold=trim_rms)

    temp_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm_int16 = np.clip(trimmed * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(temp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())

    return trimmed


def main() -> int:
    """Interactive CLI workflow for owner voice enrollment (5 to 10 phrases)."""
    parser = argparse.ArgumentParser(description="LAX Phase 9: Enroll owner voice (5-10 phrases).")
    parser.add_argument(
        "--phrases",
        type=int,
        default=5,
        help="Number of enrollment phrases to record (must be between 5 and 10, default: 5).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.5,
        help="Minimum recording duration per phrase in seconds (default: 5.5, auto-extended for longer sentences).",
    )
    args = parser.parse_args()

    config = LaxConfig()
    logger = setup_logger("enroll_speaker", config)

    min_p = int(config.get("speaker", "min_enrollment_phrases", 5))
    max_p = int(config.get("speaker", "max_enrollment_phrases", 10))
    count = max(min_p, min(max_p, args.phrases))

    verifier = SpeakerVerifier(config, logger)
    temp_dir: Path = config.resolve_path(
        config.get("speaker", "enrollment_temp_dir", "data/speaker/temp_enrollment")
    )
    out_path: Path = verifier.embedding_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    embeddings: list[np.ndarray] = []
    temp_files: list[Path] = []

    print("=" * 72)
    print(f"LAX OWNER VOICE ENROLLMENT ({count} PHRASES — SILENCE TRIMMED)")
    print("Temporary recordings will be deleted immediately after embedding is saved.")
    print("=" * 72)

    try:
        for idx in range(count):
            phrase = ENROLLMENT_PHRASES[idx]
            print(f"\n[{idx + 1}/{count}] Please prepare to read aloud:")
            print(f'    "{phrase}"')
            input("Press ENTER when ready to record...")

            temp_wav = temp_dir / f"enroll_phrase_{idx + 1}.wav"
            temp_files.append(temp_wav)
            pcm = record_phrase_to_temp_wav(
                temp_wav,
                phrase_text=phrase,
                base_duration_s=args.duration,
                sample_rate=verifier.sample_rate,
                trim_rms=verifier.trim_rms_threshold,
            )

            if pcm.size < int(verifier.sample_rate * 0.5):
                print("[ERROR] Recording was mostly silence. Please speak clearly near the microphone.")
                return 1

            emb = verifier.compute_embedding(pcm)
            if emb is None:
                print(
                    "[ERROR] Could not extract speaker embedding. Ensure models/sherpa/wespeaker_en_voxceleb_CAM++.onnx exists."
                )
                return 1
            embeddings.append(emb)
            print(
                f"    -> Captured silence-trimmed phrase #{idx + 1} ({pcm.size / verifier.sample_rate:.2f}s voiced, norm={np.linalg.norm(emb):.3f})"
            )

        avg_emb = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(avg_emb))
        if norm > 1e-8:
            avg_emb /= norm

        pairwise_scores: list[float] = []
        centroid_scores: list[float] = []
        for i in range(len(embeddings)):
            centroid_scores.append(float(np.dot(embeddings[i], avg_emb)))
            for j in range(i + 1, len(embeddings)):
                pairwise_scores.append(float(np.dot(embeddings[i], embeddings[j])))

        min_pair = min(pairwise_scores) if pairwise_scores else 1.0
        mean_pair = (sum(pairwise_scores) / len(pairwise_scores)) if pairwise_scores else 1.0
        max_pair = max(pairwise_scores) if pairwise_scores else 1.0
        min_centroid = min(centroid_scores) if centroid_scores else 1.0

        print("\n" + "-" * 72)
        print("OWNER INTRA-SPEAKER SIMILARITY REPORT (WeSpeaker English VoxCeleb CAM++)")
        print(f"Pairwise Cosine Similarity : min={min_pair:.3f} | mean={mean_pair:.3f} | max={max_pair:.3f}")
        print(f"Similarity to Voiceprint   : min={min_centroid:.3f} | mean={sum(centroid_scores)/len(centroid_scores):.3f}")
        print(
            f"Note: Choosing a strict false-accept threshold requires comparing against non-owner (impostor) samples. "
            f"Your lowest genuine phrase scored {min_centroid:.3f} against the averaged voiceprint "
            f"(config.toml currently sets cosine_threshold = {verifier.threshold:.2f})."
        )
        print("-" * 72)

        np.save(str(out_path), avg_emb)
        print(f"\n[SUCCESS] Saved averaged owner voice embedding to: {out_path}")
        return 0

    finally:
        for tf in temp_files:
            if tf.is_file():
                try:
                    tf.unlink()
                except OSError:
                    pass
        if temp_dir.is_dir():
            shutil.rmtree(temp_dir, ignore_errors=True)
        print("[PRIVACY] Deleted all temporary enrollment WAV recordings from disk.")


if __name__ == "__main__":
    sys.exit(main())
