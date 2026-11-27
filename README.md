# LAX — Local AI eXperience

LAX is a 100% offline, voice-controlled personal AI companion for Windows 10/11 (Python 3.11, 64-bit), engineered to run on an Intel Core i3 CPU with 4 GB RAM and integrated graphics under a 1.5 GB total memory budget.

## Architecture

LAX uses four isolated processes connected by `multiprocessing` queues (`lax/core/ipc.py`):
1. **LAX-Audio (`lax/audio/`)**: Microphone capture (`sounddevice`), Silero VAD (`sherpa-onnx`), wake-word spotting (`"Hey LAX"`), English/multilingual speaker verification (`wespeaker_en_voxceleb_cam++.onnx`), barge-in interruption, and sentence audio playback with real-time RMS lip-sync.
2. **LAX-Speech (`lax/audio/asr.py`, `lax/audio/tts.py`)**: Streaming int8 Zipformer ASR and in-process Piper VITS TTS via `sherpa_onnx.OfflineTts` (keeps the voice loaded in RAM across sentences).
3. **LAX-Brain (`lax/brain/`, `lax/memory/`, `lax/automation/`)**: Threaded `llama-server` HTTP client with prefix prompt caching, UTF-8 streaming, mid-stream cancellation, adaptive persona engine, broad distress safety guardrails, MFCC/pitch/energy + int8 ONNX emotion estimation, SQLite3 + FTS5 long-term memory, and a rule-first allowlisted desktop automation registry.
4. **LAX-GUI (`lax/gui/`)**: Tkinter desktop interface with a pre-composited layered PNG avatar (blinking, breathing, blush overlay, RMS lip-sync), voice activity indicator, conversation view, and SQLite memory manager.

## Setup on Windows 10/11 (Python 3.11 64-bit)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Official Offline Binaries & Models

Place the required local models in `models/`:
- **llama.cpp CPU Server**: `models/llama/llama-server.exe` (`llama-b4792-bin-win-avx2-x64.zip`)
- **GGUF Model**: `models/llama/Llama-3.2-1B-Instruct-Q4_K_M.gguf` or `qwen2.5-0.5b-instruct-q4_k_m.gguf`
- **Silero VAD**: `models/sherpa/silero_vad.onnx`
- **Streaming ASR**: `models/sherpa/streaming-zipformer-en-20M/`
- **Wake Word KWS**: `models/sherpa/kws-zipformer-en/`
- **English/Multilingual Speaker Model**: `models/sherpa/wespeaker_en_voxceleb_cam++.onnx`
- **Piper VITS TTS Voice**: `models/piper/en_US-amy-medium.onnx`, `en_US-amy-medium.onnx.json`, and `espeak-ng-data/` (or `models/piper/piper.exe` fallback)

## Running LAX

1. **Benchmark CPU AVX2 & GGUF Models (Phase 0)**:
   ```bat
   python -m lax.scripts.benchmark --check-only
   ```
2. **Enroll Owner Voiceprint (5–10 phrases, silence-trimmed, temp WAVs auto-deleted)**:
   ```bat
   python -m lax.scripts.enroll_speaker --phrases 5
   ```
3. **Launch LAX Desktop Application**:
   ```bat
   python -m lax.main
   ```
