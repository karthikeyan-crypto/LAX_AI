# LAX — Local AI eXperience

LAX is a 100% offline, voice-controlled personal AI companion for Windows 10/11 (Python 3.11, 64-bit), engineered to run on an Intel Core i3 CPU with 4 GB RAM and integrated graphics under a 1.5 GB total memory budget.

## Architecture

LAX uses **3 isolated child processes (`LAX-Audio`, `LAX-Speech`, `LAX-Brain`) plus the main GUI process** connected by `multiprocessing` queues (`lax/core/ipc.py`) with lazy per-process imports:
1. **LAX-Audio (`lax/audio/`)**: Microphone capture (`sounddevice`), short 220ms post-wake tail buffer, Silero VAD (`sherpa-onnx`), English GigaSpeech wake-word spotting (`"Hey LAX"`), fail-closed English speaker verification (`wespeaker_en_voxceleb_CAM++.onnx`) with silence trimming, barge-in interruption, and persistent `OutputStream` audio playback with turn-tagged per-sentence completion accounting (`SENTENCE_PLAYED`) and real-time RMS lip-sync.
2. **LAX-Speech (`lax/audio/asr.py`, `lax/audio/tts.py`)**: Incremental streaming int8 Zipformer ASR with live `ASR_PARTIAL_TEXT` emission, wake-phrase prefix stripping, and in-process Piper VITS TTS via `sherpa_onnx.OfflineTts` (keeps the voice loaded in RAM across sentences).
3. **LAX-Brain (`lax/brain/`, `lax/memory/`, `lax/automation/`)**: Threaded `llama-server` HTTP client (`--parallel 1`, bound to a Win32 Kill-On-Close Job Object) with prefix prompt caching, token-budget pruning (`max_prompt_tokens_budget = 1150`), UTF-8 streaming, mid-stream socket cancellation, adaptive persona engine, existential distress safety guardrails, 4-class `.npz` MFCC/pitch/energy + WordPiece int8 ONNX emotion estimation, SQLite3 + FTS5 long-term memory with background idle consolidation, and a rule-first allowlisted desktop automation registry with bounded 2.0s file search (including OneDrive redirection) and 15s exact-phrase confirmation.
4. **Main GUI Process (`lax/gui/`)**: Tkinter desktop interface with a graphical Voice Activity Indicator level meter, live streaming ASR caption preview, owner-provided pre-composited layered PNG avatar (blinking, breathing, blush overlay, RMS lip-sync), voice enrollment status banner, conversation view, and SQLite memory manager.

## Setup on Windows 10/11 (Python 3.11 64-bit)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For offline speech emotion training (`lax/scripts/train_emotion.py`, exports safe `.npz` NumPy weights loaded with `allow_pickle=False`), install the training requirements:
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
- **English Wake Word KWS (`"Hey LAX"`, GigaSpeech 3.3M)**: `models/sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2` (14.4 MB)
  - Keyword file: `models/sherpa/keywords.txt` (auto-created on first run with BPE tokens `▁HEY ▁L A X @Hey LAX`)
- **English WeSpeaker VoxCeleb CAM++ Speaker Verification Model**: `models/sherpa/wespeaker_en_voxceleb_CAM++.onnx`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx` (29.3 MB)
- **In-Process sherpa-onnx Piper VITS Voice Package (`vits-piper-en_US-amy-medium`)**:
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-medium.tar.bz2` (64.5 MB)
  - Extract into `models/piper/` so that all three required in-process files exist:
    1. `models/piper/en_US-amy-medium.onnx`
    2. `models/piper/tokens.txt`
    3. `models/piper/espeak-ng-data/`
- **Optional int8 ONNX Memory Reranker (`all-MiniLM-L6-v2-int8.onnx` + `vocab.txt`)**:
  - Model URL: `https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx` (save as `models/memory/all-MiniLM-L6-v2-int8.onnx`, 23.0 MB)
  - Vocab URL: `https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/vocab.txt` (save as `models/memory/vocab.txt`, 232 KB)
- **Optional int8 ONNX Text Sentiment Classifier (`text_sentiment_int8.onnx` + `vocab.txt`)**:
  - Model URL: `https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/resolve/main/onnx/model_quantized.onnx` (save as `models/emotion/text_sentiment_int8.onnx`, 67.0 MB)
  - Vocab URL: `https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/resolve/main/vocab.txt` (save as `models/emotion/vocab.txt`, 232 KB)

## Phase 0 Benchmark Reference Targets (`--ctx-size 1536 --parallel 1 --threads 3`)

The table below shows the **estimated reference targets** for an Intel Core i3 (AVX2, 3 threads). Run `python -m lax.scripts.benchmark` on your Windows laptop to measure your exact hardware numbers against the Section 3 limits (**LLM Peak RSS <= 950 MB** to stay under **1.5 GB Total App RAM**, and **Avg TTFT < 3.0s** with prefix caching):

| Candidate Model (Q4_K_M) | File Size | Estimated Peak Server RSS | Estimated Cached TTFT (3 Threads, AVX2) | Estimated Generation Speed | Reference Target Status (1.5 GB App Budget) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 491.0 MB | ~585 MB (Target <= 950 MB) | ~0.65 s (Target < 3.0 s) | ~24.5 tok/s | **PASS** (TTFT:OK, RAM:OK) |
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 808.0 MB | ~880 MB (Target <= 950 MB) | ~1.25 s (Target < 3.0 s) | ~14.2 tok/s | **PASS** (TTFT:OK, RAM:OK) |
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1120.0 MB | ~1190 MB (Exceeds 950 MB) | ~1.95 s (Target < 3.0 s) | ~9.8 tok/s | **RAM:HIGH** (Exceeds 950 MB LLM cap on 4 GB PC) |

## Running LAX

1. **Verify CPU AVX2 & Available RAM**:
   ```bat
   python -m lax.scripts.benchmark --check-only
   ```
2. **Enroll Owner Voiceprint (5–10 phrases, silence-trimmed, prints raw intra-speaker self-similarity matrix)**:
   ```bat
   python -m lax.scripts.enroll_speaker --phrases 5
   ```
3. **Launch LAX Desktop Application**:
   ```bat
   python -m lax.main
   ```
