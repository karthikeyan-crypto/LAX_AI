"""Offline Speech Emotion Training Script (scikit-learn + numpy/scipy on RAVDESS, CREMA-D, TESS).

Extracts 30-dimensional MFCC, pitch, and RMS energy features using lax.brain.emotion
(no librosa, no PyTorch) and trains a compact linear/MLP softmax classifier exported
as pure numpy weights so scikit-learn is NOT needed at runtime.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import wave
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from lax.brain.emotion import compute_mfcc_pitch_energy_features

# Target 3-class mapping: 0 = happiness, 1 = sadness, 2 = frustration
LABEL_NAMES: dict[int, str] = {0: "happiness", 1: "sadness", 2: "frustration"}


def load_wav_mono_16k(wav_path: Path) -> np.ndarray | None:
    """Read a 16-bit PCM WAV file into a float32 mono array."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if sampwidth != 2 or n_frames < 800:
                return None
            raw = wf.readframes(n_frames)
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if n_channels > 1:
                pcm = pcm.reshape(-1, n_channels).mean(axis=1)
            # Resample coarsely if not 16kHz
            if framerate != 16000 and framerate > 0:
                duration = pcm.shape[0] / float(framerate)
                target_len = int(duration * 16000)
                if target_len > 400:
                    pcm = np.interp(
                        np.linspace(0.0, 1.0, target_len),
                        np.linspace(0.0, 1.0, pcm.shape[0]),
                        pcm,
                    ).astype(np.float32)
            return pcm
    except Exception:
        return None


def infer_emotion_label_from_filename(wav_path: Path) -> int | None:
    """Parse standard RAVDESS, CREMA-D, or TESS filename conventions into 0 (happy), 1 (sad), 2 (frustrated/angry)."""
    name = wav_path.stem.upper()

    # RAVDESS: 03-01-XX-... where 03=happy, 04=sad, 05=angry
    parts = name.split("-")
    if len(parts) >= 3 and parts[0].isdigit() and parts[2].isdigit():
        emo_code = parts[2]
        if emo_code == "03":
            return 0
        if emo_code == "04":
            return 1
        if emo_code in ("05", "07"):
            return 2

    # CREMA-D: 1001_DFA_HAP_XX.wav
    if "_HAP_" in name or "HAPPY" in name:
        return 0
    if "_SAD_" in name or "SAD" in name:
        return 1
    if "_ANG_" in name or "_DIS_" in name or "ANGRY" in name or "FRUST" in name:
        return 2

    return None


def main() -> int:
    """Train offline speech emotion classifier and export runtime-free numpy weights."""
    parser = argparse.ArgumentParser(
        description="Train offline LAX speech emotion classifier on RAVDESS / CREMA-D / TESS WAV datasets."
    )
    parser.add_argument(
        "--dataset-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more directories containing RAVDESS, CREMA-D, or TESS .wav files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/emotion/speech_emotion_clf.pkl"),
        help="Output pickle path containing pure numpy weights (default: models/emotion/speech_emotion_clf.pkl).",
    )
    args = parser.parse_args()

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for d in args.dataset_dirs:
        if not d.is_dir():
            print(f"[WARNING] Dataset directory not found: {d}", file=sys.stderr)
            continue
        for wav_file in d.rglob("*.wav"):
            label = infer_emotion_label_from_filename(wav_file)
            if label is None:
                continue
            pcm = load_wav_mono_16k(wav_file)
            if pcm is None:
                continue
            feats = compute_mfcc_pitch_energy_features(pcm, sample_rate=16000)
            features_list.append(feats)
            labels_list.append(label)

    if len(features_list) < 30:
        print("[ERROR] Insufficient labeled WAV files found across provided directories.", file=sys.stderr)
        return 1

    X = np.stack(features_list, axis=0)
    y = np.array(labels_list, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit(X_train_norm, y_train)

    preds = clf.predict(X_test_norm)
    print(classification_report(y_test, preds, target_names=["happiness", "sadness", "frustration"]))

    # Export pure numpy weights so scikit-learn is NOT needed at runtime
    runtime_bundle = {
        "mean": scaler.mean_.astype(np.float32),
        "std": scaler.scale_.astype(np.float32),
        "weights": clf.coef_.T.astype(np.float32),  # (30, 3)
        "bias": clf.intercept_.astype(np.float32),  # (3,)
        "labels": LABEL_NAMES,
    }

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        pickle.dump(runtime_bundle, fp)

    print(f"[SUCCESS] Exported runtime numpy emotion weights to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
