# LAX — Local AI eXperience

LAX is an offline, voice-controlled AI desktop companion for Windows 10/11 (Python 3.11, 64-bit). The checked-in configuration defaults to Qwen2.5-0.5B-Instruct (Q4_K_M), matching the 4 GB Intel i3 laptop used for development. Actual memory use depends on Windows, model settings, and optional components; run the benchmark on the target machine instead of assuming a fixed RAM figure.

## Architecture

LAX uses **3 isolated child processes (`LAX-Audio`, `LAX-Speech`, `LAX-Brain`) plus the main GUI process** connected by `multiprocessing` queues (`lax/core/ipc.py`) with lazy per-process imports:
1. **LAX-Audio (`lax/audio/`)**: Microphone capture (`sounddevice`), fresh-frame post-wake Silero VAD (`sherpa-onnx`), English GigaSpeech wake-word spotting (configured default: `"LAX DADDYS HOME"`), fail-closed English speaker verification (`wespeaker_en_voxceleb_CAM++.onnx`) with silence trimming, barge-in interruption, and persistent `OutputStream` audio playback with turn-tagged per-sentence completion accounting (`SENTENCE_PLAYED`) and real-time RMS lip-sync.
2. **LAX-Speech (`lax/audio/asr.py`, `lax/audio/tts.py`)**: Incremental streaming int8 Zipformer ASR with live `ASR_PARTIAL_TEXT` emission, wake-phrase prefix stripping, and in-process Piper VITS TTS via `sherpa_onnx.OfflineTts` using `models/piper/lexicon-en-us.txt` (keeps the voice loaded in RAM across sentences).
3. **LAX-Brain (`lax/brain/`, `lax/memory/`, `lax/automation/`)**: Threaded `llama-server` HTTP client (`--parallel 1`, bound to a Win32 Kill-On-Close Job Object) with prefix prompt caching, token-budget pruning (`max_prompt_tokens_budget = 1150`), UTF-8 streaming, mid-stream socket cancellation, adaptive persona engine (4 rotating blush variants + LLM blushing mood), existential distress safety guardrails with configurable crisis helpline (`Tele-MANAS: 14416 / 1800-891-4416`), 4-class `.npz` MFCC/pitch/energy + WordPiece int8 ONNX emotion estimation, SQLite3 + FTS5 long-term memory with background idle consolidation, and a rule-first allowlisted desktop automation registry with bounded 2.0s file search (including OneDrive redirection) and 15s exact-phrase confirmation.
4. **Main GUI Process (`lax/gui/`)**: Tkinter desktop interface with a graphical Voice Activity Indicator level meter, live streaming ASR caption preview, owner-provided animated GIF avatar (`lax_avatar.gif`, preferred) with a seven-layer PNG fallback (blinking, breathing, blush overlay, RMS lip-sync for layered mode), voice enrollment status banner, conversation view, and SQLite memory manager.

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
  - Use a Windows CPU build that matches the processor's instruction-set support. The development laptop used for this configuration reports `AVX2 = NO`, so it requires a non-AVX2 build; the AVX2-only package is not compatible with that CPU.
- **Default GGUF model (matches `lax/config.toml`)**:
  - `models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf` (`https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf`, approximately 491 MB). This is the model used in the current 4 GB development setup.
- **Optional alternative GGUF models (not the default)**:
  - `models/llama/Llama-3.2-1B-Instruct-Q4_K_M.gguf` (`https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf`, approximately 808 MB). Benchmark memory before switching on a 4 GB laptop.
  - `models/llama/qwen2.5-1.5b-instruct-q4_k_m.gguf` (`https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf`, approximately 1.12 GB). Not recommended for the current 4 GB setup without a successful memory benchmark.
- **Silero VAD**: `models/sherpa/silero_vad.onnx`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx` (1.8 MB)
- **Streaming ASR (int8 Zipformer)**: `models/sherpa/streaming-zipformer-en-20M/`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2` (29.5 MB)
- **English Wake Word KWS (`"LAX DADDYS HOME"`, GigaSpeech 3.3M)**: `models/sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2` (14.4 MB)
  - Keyword file: `models/sherpa/keywords.txt` (generated and verified against `tokens.txt` and `bpe.model` using `sherpa-onnx` `text2token`; check `data/logs/audio.log` for `"Initialized sherpa-onnx English GigaSpeech WakeWordSpotter for 'LAX DADDYS HOME'."`)
  - Manual CLI generation command if customizing the wake phrase:
    ```bat
    echo LAX DADDYS HOME @LAX_DADDYS_HOME > models\sherpa\keywords_raw.txt
    sherpa-onnx-cli text2token --tokens models\sherpa\sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01\tokens.txt --tokens-type bpe --bpe-model models\sherpa\sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01\bpe.model models\sherpa\keywords_raw.txt models\sherpa\keywords.txt
    ```
- **English WeSpeaker VoxCeleb CAM++ Speaker Verification Model**: `models/sherpa/wespeaker_en_voxceleb_CAM++.onnx`
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx` (29.3 MB)
- **In-Process sherpa-onnx Piper VITS Voice Package (`vits-piper-en_US-amy-medium`)**:
  - URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-medium.tar.bz2` (64.5 MB)
  - Extract into `models/piper/` so that the following required in-process files exist:
    1. `models/piper/en_US-amy-medium.onnx`
    2. `models/piper/tokens.txt`
    3. `models/piper/espeak-ng-data/`
    4. `models/piper/lexicon-en-us.txt` (English lexicon required by the tested Sherpa-ONNX VITS configuration)
- **Optional int8 ONNX Memory Reranker (`all-MiniLM-L6-v2-int8.onnx` + `vocab.txt`)**:
  - Model URL: `https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx` (save as `models/memory/all-MiniLM-L6-v2-int8.onnx`, 23.0 MB)
  - Vocab URL: `https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/vocab.txt` (save as `models/memory/vocab.txt`, 232 KB)
- **Optional int8 ONNX Text Sentiment Classifier (`text_sentiment_int8.onnx` + `vocab.txt`)**:
  - Model URL: `https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/resolve/main/onnx/model_quantized.onnx` (save as `models/emotion/text_sentiment_int8.onnx`, 67.0 MB)
  - Vocab URL: `https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/resolve/main/vocab.txt` (save as `models/emotion/vocab.txt`, 232 KB)

## Phase 0 Benchmark Table (`--ctx-size 1536 --parallel 1 --threads 3`)

Run `python -m lax.scripts.benchmark` on the target laptop and record the measured values. The figures below are intentionally left unclaimed until measured on that machine; peak RAM and time-to-first-token depend on the CPU, OS load, and selected model.

| Model (Q4_K_M) | File Size | Peak Server RSS | Cached TTFT | Generation Speed | Status in this project |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | ~491 MB | Not measured here | Not measured here | Not measured here | **Configured default** |
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | ~808 MB | Not measured here | Not measured here | Not measured here | Optional; benchmark first |
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | ~1.12 GB | Not measured here | Not measured here | Not measured here | Not recommended for current 4 GB setup |

## Exporting Pure Python Repository (Without Web Preview Harness)

When pushing to GitHub from your local machine, you can remove the web-preview wrapper files on your main branch with:
```bat
git rm -rf src index.html server.ts package.json tsconfig.json vite.config.ts metadata.json .env.example
```

## Running LAX

The checked-in `lax/config.toml` is configured for the Qwen2.5-0.5B model, the `LAX DADDYS HOME` wake phrase, and the owner label `Karthi`. Keep the model file and personal runtime data out of Git; `.gitignore` excludes `models/`, `data/`, virtual environments, and local voiceprint files.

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
