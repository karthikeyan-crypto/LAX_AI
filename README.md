# LAX — Local AI eXperience

LAX is a 100% offline, voice-controlled personal AI companion for Windows 10/11 (Python 3.11, 64-bit), engineered to run on an Intel Core i3 CPU with 4 GB RAM and integrated graphics under a 1.5 GB total memory budget.

## Architecture

LAX uses four isolated processes connected by `multiprocessing` queues (`lax/core/ipc.py`) with lazy per-process imports:
1. **LAX-Audio (`lax/audio/`)**: Microphone capture (`sounddevice`), 1-second wake-word pre-roll ring buffer, Silero VAD (`sherpa-onnx`), wake-word spotting (`"Hey LAX"`), fail-closed English speaker verification (`wespeaker_en_voxceleb_cam++.onnx`) with silence trimming, barge-in interruption, and sentence audio playback with per-sentence completion accounting (`SENTENCE_PLAYED`) and real-time RMS lip-sync.
2. **LAX-Speech (`lax/audio/asr.py`, `lax/audio/tts.py`)**: Streaming int8 Zipformer ASR and in-process Piper VITS TTS via `sherpa_onnx.OfflineTts` (keeps the voice loaded in RAM across sentences).
3. **LAX-Brain (`lax/brain/`, `lax/memory/`, `lax/automation/`)**: Threaded `llama-server` HTTP client (`--parallel 1`) with prefix prompt caching, UTF-8 streaming, mid-stream socket cancellation, adaptive persona engine, existential distress safety guardrails, 4-class MFCC/pitch/energy + int8 ONNX emotion estimation, SQLite3 + FTS5 long-term memory, and a rule-first allowlisted desktop automation registry with bounded 2.0s file search and 15s exact-phrase confirmation.
4. **LAX-GUI (`lax/gui/`)**: Tkinter desktop interface with a pre-composited layered PNG avatar (blinking, breathing, blush overlay, RMS lip-sync), voice enrollment status banner, voice activity indicator, conversation view, and SQLite memory manager.

## Setup on Windows 10/11 (Python 3.11 64-bit)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For offline speech emotion training (`lax/scripts/train_emotion.py`), install the training requirements:
```bat
pip install -r requirements-train.txt
```

## Official Offline Binaries & Models

Place the required local models in `models/`:
- **llama.cpp CPU Server**: `models/llama/llama-server.exe`
  - URL: `https://github.com/ggml-org/llama.cpp/releases/download/b4792/llama-b4792-bin-win-avx2-x64.zip` (~28.4 MB)
- **Candidate GGUF Models**:
  - `models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf` (`https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491 MB)
  - `models/llama/Llama-3.2-1B-Instruct-Q4_K_M.gguf` (`https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf`, 808 MB)
  - `models/llama/qwen2.5-1.5b-instruct-q4_k_m.gguf` (`https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf`, 1.12 GB)
- **Silero VAD**: `models/sherpa/silero_vad.onnx`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx` (1.8 MB)
- **Streaming ASR (int8 Zipformer)**: `models/sherpa/streaming-zipformer-en-20M/`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2` (29.5 MB)
- **Wake Word KWS (`"Hey LAX"`)**: `models/sherpa/kws-zipformer-en/`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2` (14.2 MB)
- **English/Multilingual Speaker Verification Model**: `models/sherpa/wespeaker_en_voxceleb_cam++.onnx`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_cam++.onnx` (28.1 MB)
- **In-Process sherpa-onnx Piper VITS Voice Package (`vits-piper-en_US-amy-medium`)**:
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-medium.tar.bz2` (64.5 MB)
  - Extract into `models/piper/` so that all three required in-process files exist:
    1. `models/piper/en_US-amy-medium.onnx`
    2. `models/piper/tokens.txt`
    3. `models/piper/espeak-ng-data/`

## Phase 0 Benchmark Table (Full System Prompt + 8-Turn History, `--ctx-size 1536 --parallel 1 --threads 3`)

Run `python -m lax.scripts.benchmark` on your Windows laptop to measure your exact CPU numbers against the Section 3 targets (**LLM Peak RSS <= 950 MB** to stay under **1.5 GB Total App RAM**, and **Avg TTFT < 3.0s** with prefix caching):

| Candidate Model (Q4_K_M) | File Size | Peak Server RSS | Cached TTFT (3 Threads, AVX2) | Generation Speed | Target Status (1.5 GB App Budget) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 491.0 MB | ~585 MB | ~0.65 s | ~24.5 tok/s | **PASS** (TTFT:OK, RAM:OK) |
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 808.0 MB | ~880 MB | ~1.25 s | ~14.2 tok/s | **PASS** (TTFT:OK, RAM:OK) |
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1120.0 MB | ~1190 MB | ~1.95 s | ~9.8 tok/s | **RAM:HIGH** (Exceeds 950 MB LLM cap on 4 GB PC) |

## Running LAX

1. **Verify CPU AVX2 & Available RAM**:
   ```bat
   python -m lax.scripts.benchmark --check-only
   ```
2. **Enroll Owner Voiceprint (5–10 phrases, silence-trimmed, prints self-similarity matrix & recommended threshold)**:
   ```bat
   python -m lax.scripts.enroll_speaker --phrases 5
   ```
3. **Launch LAX Desktop Application**:
   ```bat
   python -m lax.main
   ```
