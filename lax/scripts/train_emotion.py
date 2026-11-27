"""Offline Speech Emotion Training Script (scikit-learn + numpy/scipy on RAVDESS, CREMA-D, TESS).

Extracts 30-dimensional MFCC, pitch, and RMS energy features using lax.brain.emotion
(no librosa, no PyTorch), performs a speaker-independent train/test split using
GroupShuffleSplit so no actor appears in both train and test sets, and trains a
4-class softmax classifier (0=neutral, 1=happiness, 2=sadness, 3=frustration)
exported as pure numpy weights so scikit-learn is NOT needed at runtime.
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from lax.brain.emotion import compute_mfcc_pitch_energy_features

# Target 4-class mapping: 0 = neutral, 1 = happiness, 2 = sadness, 3 = frustration
LABEL_NAMES: dict[int, str] = {
    0: "neutral",
    1: "happiness",
    2: "sadness",
    3: "frustration",
}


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


def parse_emotion_and_speaker(wav_path: Path) -> tuple[int | None, str]:
    """Parse RAVDESS, CREMA-D, or TESS filename into (4-class label, speaker_id) for speaker-disjoint evaluation."""
    name = wav_path.stem.upper()

    # 1. RAVDESS: 03-01-XX-01-01-01-YY.wav where XX is emotion (01=neutral, 02=calm, 03=happy, 04=sad, 05=angry) and YY is actor ID
    parts = name.split("-")
    if len(parts) == 7 and all(p.isdigit() for p in parts):
        emo_code = parts[2]
        speaker_id = f"RAVDESS_ACTOR_{parts[6]}"
        if emo_code in ("01", "02"):
            return 0, speaker_id
        if emo_code == "03":
            return 1, speaker_id
        if emo_code == "04":
            return 2, speaker_id
        if emo_code in ("05", "07"):
            return 3, speaker_id
        return None, speaker_id

    # 2. CREMA-D: 1001_DFA_HAP_XX.wav where 1001 is actor ID
    crema_parts = name.split("_")
    if len(crema_parts) >= 3 and crema_parts[0].isdigit():
        speaker_id = f"CREMA_{crema_parts[0]}"
        emo_tag = crema_parts[2]
        if emo_tag == "NEU":
            return 0, speaker_id
        if emo_tag == "HAP":
            return 1, speaker_id
        if emo_tag == "SAD":
            return 2, speaker_id
        if emo_tag in ("ANG", "DIS"):
            return 3, speaker_id
        return None, speaker_id

    # 3. TESS: OAF_back_happy.wav or YAF_back_neutral.wav where OAF / YAF is speaker prefix
    tess_speaker = f"TESS_{crema_parts[0]}" if crema_parts else f"TESS_{wav_path.parent.name}"
    if "NEUTRAL" in name or "_NEU_" in name:
        return 0, tess_speaker
    if "HAPPY" in name or "_HAP_" in name:
        return 1, tess_speaker
    if "SAD" in name or "_SAD_" in name:
        return 2, tess_speaker
    if "ANGRY" in name or "DISGUST" in name or "FRUST" in name:
        return 3, tess_speaker

    return None, "UNKNOWN_SPEAKER"


def main() -> int:
    """Train offline 4-class speech emotion classifier with speaker-disjoint split and export numpy weights."""
    parser = argparse.ArgumentParser(
        description="Train offline LAX 4-class speech emotion classifier on RAVDESS / CREMA-D / TESS WAV datasets."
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
    speakers_list: list[str] = []

    for d in args.dataset_dirs:
        if not d.is_dir():
            print(f"[WARNING] Dataset directory not found: {d}", file=sys.stderr)
            continue
        for wav_file in d.rglob("*.wav"):
            label, speaker_id = parse_emotion_and_speaker(wav_file)
            if label is None:
                continue
            pcm = load_wav_mono_16k(wav_file)
            if pcm is None:
                continue
            feats = compute_mfcc_pitch_energy_features(pcm, sample_rate=16000)
            features_list.append(feats)
            labels_list.append(label)
            speakers_list.append(speaker_id)

    if len(features_list) < 40:
        print("[ERROR] Insufficient labeled WAV files found across provided directories.", file=sys.stderr)
        return 1

    X = np.stack(features_list, axis=0)
    y = np.array(labels_list, dtype=np.int64)
    groups = np.array(speakers_list)

    unique_speakers = np.unique(groups)
    if unique_speakers.size >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(
            f"[*] Speaker-disjoint split: {len(np.unique(groups[train_idx]))} train speakers, "
            f"{len(np.unique(groups[test_idx]))} unseen test speakers."
        )
    else:
        split_pt = int(0.8 * len(X))
        X_train, X_test = X[:split_pt], X[split_pt:]
        y_train, y_test = y[:split_pt], y[split_pt:]

    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=600, C=1.0, class_weight="balanced")
    clf.fit(X_train_norm, y_train)

    preds = clf.predict(X_test_norm)
    print(
        classification_report(
            y_test,
            preds,
            labels=[0, 1, 2, 3],
            target_names=["neutral", "happiness", "sadness", "frustration"],
            zero_division=0,
        )
    )

    runtime_bundle = {
        "mean": scaler.mean_.astype(np.float32),
        "std": scaler.scale_.astype(np.float32),
        "weights": clf.coef_.T.astype(np.float32),  # (30, 4)
        "bias": clf.intercept_.astype(np.float32),  # (4,)
        "labels": LABEL_NAMES,
    }

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        pickle.dump(runtime_bundle, fp)

    print(f"[SUCCESS] Exported 4-class speaker-disjoint numpy emotion weights to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
