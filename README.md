<a id="top"></a>

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=230&section=header&text=LAX&fontSize=84&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Local%20AI%20eXperience&descAlignY=62&descSize=24" width="100%" alt="LAX banner"/>

# ⚡ LAX — Local AI eXperience

<a href="https://github.com/karthikeyan-crypto/LAX_AI"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1400&color=36BCF7&center=true&vCenter=true&width=720&height=40&lines=Offline-first+desktop+AI;Engineered+for+the+laptop+you+actually+own;Voice+%2B+text+%C2%B7+CPU-only+%C2%B7+local-first" alt="Typing animation"/></a>

**Offline-first desktop AI. Engineered for the laptop you actually own.**

A resource-aware voice and text AI companion for Windows, designed around local CPU inference and a strict memory budget.

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11"/>
<img src="https://img.shields.io/badge/Platform-Windows%2010/11-0078D6?style=for-the-badge&logo=windows&logoColor=white" alt="Platform Windows 10/11"/>
<img src="https://img.shields.io/badge/AI-Local-First-2E8B57?style=for-the-badge&logo=probot&logoColor=white" alt="AI Local-First"/>
<img src="https://img.shields.io/badge/Inference-CPU-Only-555555?style=for-the-badge&logo=intel&logoColor=white" alt="Inference CPU-Only"/>
<br/>
<img src="https://img.shields.io/badge/Runtime-llama.cpp-7F52FF?style=for-the-badge&logo=cplusplus&logoColor=white" alt="Runtime llama.cpp"/>
<img src="https://img.shields.io/badge/Memory-SQLite%20FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="Memory SQLite FTS5"/>
<img src="https://img.shields.io/badge/Voice-sherpa-onnx-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="Voice sherpa-onnx"/>
<img src="https://img.shields.io/badge/Status-Active%20Development-orange?style=for-the-badge&logo=githubactions&logoColor=white" alt="Status Active Development"/>

<br/>

<a href="https://github.com/karthikeyan-crypto/LAX_AI/stargazers"><img src="https://img.shields.io/github/stars/karthikeyan-crypto/LAX_AI?style=flat-square&logo=github&color=yellow" alt="Stars"/></a>
<a href="https://github.com/karthikeyan-crypto/LAX_AI/commits/main"><img src="https://img.shields.io/github/last-commit/karthikeyan-crypto/LAX_AI?style=flat-square&color=blue" alt="Last commit"/></a>
<a href="https://github.com/karthikeyan-crypto/LAX_AI/issues"><img src="https://img.shields.io/github/issues/karthikeyan-crypto/LAX_AI?style=flat-square&color=red" alt="Issues"/></a>

<br/>

[**🧩 Architecture**](#-2-system-architecture) &nbsp;·&nbsp; [**🚀 Setup**](#-10-setup-and-installation) &nbsp;·&nbsp; [**🔧 Configuration**](#-11-configuration-reference) &nbsp;·&nbsp; [**📊 Benchmarks**](#-12-benchmarking-and-performance-methodology) &nbsp;·&nbsp; [**🚧 Limitations**](#-13-current-limitations) &nbsp;·&nbsp; [**🔒 Security**](#-14-security-and-privacy)

</div>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

> [!NOTE]
> **Project philosophy** — LAX is built to make useful AI fit the hardware that is actually available. Every model, process, thread, context window, audio buffer, and optional feature has a resource cost.

LAX is a local-first voice and text AI application for Windows 10/11. I built it because I wanted a personal AI system that could run on **my own laptop**, rather than assuming access to a powerful GPU, a cloud inference service, or a paid API. The central engineering problem is therefore not simply connecting an LLM to a chatbot: it is coordinating speech, inference, memory, desktop automation, and a GUI inside a tight CPU and RAM budget.

The project is developed on a modest machine with an Intel Core i3 CPU, 4 GB RAM, integrated graphics, no discrete GPU, and no AVX2 support. The checked-in configuration uses **Qwen2.5-0.5B-Instruct in Q4_K_M GGUF format** with CPU-only inference. Models and personal runtime data are downloaded or created locally and are not committed to this repository.

## 🔭 At a glance

| | Technical snapshot |
|:--|:--|
| **Target hardware** | Intel Core i3 · 4 GB RAM · Intel UHD · no AVX2 |
| **Default LLM** | Qwen2.5-0.5B-Instruct · GGUF Q4_K_M · approximately 491 MB |
| **Inference** | Local llama.cpp server · CPU-only · loopback address |
| **Voice stack** | sherpa-onnx · Zipformer ASR/KWS · Silero VAD · WeSpeaker · Piper TTS |
| **Application stack** | Python 3.11 · Tkinter · SQLite/FTS5 · ONNX Runtime |
| **Data boundary** | Conversation memory, voiceprint, logs, and models stay on the device |

## ✨ Core capabilities

| 🎙️ **Voice interface** | 🧠 **Local intelligence** | 💾 **Persistent memory** |
|:--|:--|:--|
| Wake-word detection, VAD, streaming speech recognition, speaker verification, and local TTS | Quantized GGUF model served locally, bounded context, and resource-aware worker processes | SQLite + FTS5 retrieval, optional semantic embeddings, and memory management |

| 🖥️ **Desktop actions** | 🎭 **Desktop experience** | 🔒 **Privacy and control** |
|:--|:--|:--|
| Rule-first commands, Windows volume control, and explicitly allowlisted targets | Tkinter chat interface, live captions, activity feedback, and an animated avatar | Loopback-only LLM server, local data, speaker checks, confirmations, and action audit logs |

<details>
<summary><strong>📚 Explore the documentation</strong> &nbsp;<sub>(click to expand)</sub></summary>

- [1. Engineering goals](#-1-engineering-goals)
- [2. System architecture](#-2-system-architecture)
- [3. Voice interaction pipeline](#-3-voice-interaction-pipeline)
- [4. Local LLM inference and resource controls](#-4-local-llm-inference-and-resource-controls)
- [5. Memory and conversation context](#-5-memory-and-conversation-context)
- [6. Emotion and persona layer](#-6-emotion-and-persona-layer)
- [7. Allowlisted desktop automation](#-7-allowlisted-desktop-automation)
- [8. Desktop GUI and avatar](#-8-desktop-gui-and-avatar)
- [9. Repository layout](#-9-repository-layout)
- [10. Setup and installation](#-10-setup-and-installation)
- [11. Configuration reference](#-11-configuration-reference)
- [12. Benchmarking and performance methodology](#-12-benchmarking-and-performance-methodology)
- [13. Current limitations](#-13-current-limitations)
- [14. Security and privacy](#-14-security-and-privacy)
- [15. Project status](#-15-project-status)
- [License](#-license)

</details>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🎯 1. Engineering goals

| Goal | Design decision |
|---|---|
| Run without cloud inference | Local llama.cpp server bound to loopback (`127.0.0.1`) |
| Fit a 4 GB RAM machine | Small quantized LLM, bounded context, limited threads, optional ONNX components |
| Run without a dedicated GPU | CPU inference with `--n-gpu-layers 0` |
| Support a CPU without AVX2 | Use a compatible non-AVX2 Windows llama.cpp build |
| Keep voice interaction responsive | Separate audio capture, speech processing, and LLM work into processes |
| Avoid unnecessary model reloads | Keep speech/TTS engines resident in their worker process |
| Keep personal data local | SQLite memory, voiceprint, logs, and model files stay on the device |
| Restrict desktop actions | Deterministic command matching, explicit allowlist, speaker verification, and confirmation for risky actions |

> [!IMPORTANT]
> This is a **hardware-constrained desktop AI project**, not a claim that a 0.5B model has the reasoning quality of a large cloud model. The smaller model is an intentional compatibility trade-off. It is useful for testing a fully local architecture on limited hardware, but it can still misunderstand requests, repeat itself, or produce weak answers.

<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🧩 2. System architecture

LAX runs a Tkinter main process and three worker processes. Inter-process communication uses message queues defined in `lax/core/ipc.py`. Audio, speech, and reasoning workloads are separated so a slow LLM response does not directly block microphone capture or GUI event handling.

```mermaid
flowchart TB
    U([User: microphone or chat input])
    GUI[Main GUI process<br/>Tkinter + avatar + memory controls]
    A[LAX-Audio process<br/>Capture + VAD + wake word + speaker check]
    S[LAX-Speech process<br/>Streaming ASR + Piper TTS]
    B[LAX-Brain process<br/>Context + persona + memory + automation]
    L[llama.cpp server<br/>Qwen2.5-0.5B Q4_K_M]
    DB[(SQLite + FTS5 memory)]
    WIN[/Approved Windows actions/]

    U --> A
    U --> GUI
    A <-->|IPC queues| S
    A <-->|IPC queues| B
    S <-->|IPC queues| B
    GUI <-->|IPC queues| B
    B <--> L
    B <--> DB
    B --> WIN
    S --> GUI

    classDef user fill:#6e40c9,stroke:#d2a8ff,color:#fff,stroke-width:2px
    classDef ui fill:#1f6feb,stroke:#79c0ff,color:#fff,stroke-width:2px
    classDef audio fill:#0e8a6d,stroke:#56d4a8,color:#fff,stroke-width:2px
    classDef speech fill:#bf8700,stroke:#f2cc60,color:#fff,stroke-width:2px
    classDef brain fill:#cf222e,stroke:#ff7b72,color:#fff,stroke-width:2px
    classDef store fill:#30363d,stroke:#8b949e,color:#fff,stroke-width:2px
    class U user
    class GUI ui
    class A audio
    class S speech
    class B brain
    class L,DB,WIN store
```

### Process responsibilities

| Process | Main modules | Responsibility |
|---|---|---|
| Main GUI | `lax/gui/app.py`, `lax/gui/avatar.py` | Tkinter UI, conversation display, microphone activity meter, avatar rendering, and memory controls |
| LAX-Audio | `lax/audio/capture.py`, `vad.py`, `wakeword.py`, `speaker.py`, `barge_in.py`, `playback.py` | Microphone capture, voice activity detection, wake-word spotting, owner voice verification, interruption detection, and audio playback |
| LAX-Speech | `lax/audio/asr.py`, `lax/audio/tts.py` | Streaming speech-to-text and local text-to-speech |
| LAX-Brain | `lax/brain/`, `lax/memory/`, `lax/automation/` | LLM lifecycle, prompt/context construction, emotion and persona logic, persistent memory, and allowlisted computer actions |

The workers communicate through typed IPC events rather than sharing GUI objects or directly calling each other's internal functions. Imports are performed inside worker entry points where practical, reducing unnecessary module loading in processes that do not need those libraries.

<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🎤 3. Voice interaction pipeline

```mermaid
flowchart LR
    M([Mic<br/>16 kHz mono · 30 ms]) --> V[Silero VAD]
    V --> K[Wake word<br/>Zipformer KWS]
    K --> SV[Speaker verification<br/>WeSpeaker CAM++]
    SV --> ASR[Streaming ASR<br/>int8 Zipformer]
    ASR --> BR[LAX-Brain<br/>llama.cpp]
    BR --> T[Piper TTS<br/>Amy medium]
    T --> P([Playback])
    P -. verified barge-in .-> BR

    classDef io fill:#6e40c9,stroke:#d2a8ff,color:#fff,stroke-width:2px
    classDef st fill:#0e8a6d,stroke:#56d4a8,color:#fff,stroke-width:2px
    classDef br fill:#cf222e,stroke:#ff7b72,color:#fff,stroke-width:2px
    class M,P io
    class V,K,SV,ASR,T st
    class BR br
```

### 3.1 Audio capture and wake detection

- Microphone input is captured as mono audio at **16 kHz**.
- The configured frame duration is **30 ms** (480 samples per frame at 16 kHz).
- Silero VAD (`sherpa-onnx`) detects speech activity and utterance boundaries.
- A GigaSpeech Zipformer keyword-spotting model detects the configured wake phrase: **`LAX DADDYS HOME`**.
- After wake detection, fresh microphone frames are passed to VAD so the wake phrase itself is not mistaken for the user's command.

The wake phrase is configurable in `lax/config.toml`. Its keyword file must be generated using the matching model's `tokens.txt` and `bpe.model`; arbitrary phoneme text is not interchangeable with the model's BPE vocabulary.

### 3.2 Speaker verification

The audio worker uses the WeSpeaker VoxCeleb CAM++ ONNX model through sherpa-onnx.

1. The owner records multiple enrollment phrases.
2. Silence is trimmed from captured speech.
3. A speaker embedding is extracted and normalized.
4. At runtime, a new utterance embedding is compared with the saved owner embedding using cosine similarity.
5. The configured threshold is `0.60`; the default enrollment target is five phrases.

The voiceprint is stored locally at `data/speaker/owner_embedding.npy` and is excluded from Git. Verification is a local speaker-matching feature, **not a substitute for operating-system authentication or a high-assurance biometric security system**. Short, noisy, clipped, or very different microphone recordings can be rejected.

### 3.3 Streaming ASR

The speech worker uses sherpa-onnx `OnlineRecognizer` with an **int8 Zipformer transducer**:

- 80-dimensional acoustic features.
- Greedy-search decoding.
- CPU execution provider.
- Two configured inference threads.
- 160 ms configured audio chunk interval.
- Partial transcript events are emitted to the GUI while recognition is in progress.

The ASR output is ordinary text; speaker verification and speech recognition are separate stages. Correctly identifying the enrolled speaker does not guarantee that every spoken word or wake phrase is transcribed correctly.

### 3.4 Local text-to-speech

LAX uses the Piper Amy medium VITS voice through sherpa-onnx `OfflineTts`:

- Model: `en_US-amy-medium.onnx`.
- Output sample rate: 22,050 Hz.
- CPU inference.
- The VITS engine remains loaded in the speech worker and synthesizes responses sentence by sentence.
- The English lexicon file `models/piper/lexicon-en-us.txt` is used by the current tested configuration.

Some names, expressive spellings, numbers, or uncommon words can be missing from the pronunciation lexicon. These appear as out-of-vocabulary (OOV) warnings and may be skipped or pronounced imperfectly.

### 3.5 Barge-in and playback

LAX can detect an enrolled owner's speech while it is speaking. A verified barge-in interrupts the active response, cancels the current LLM stream, and clears queued playback. Playback messages carry turn identifiers so stale audio chunks from an older response can be discarded.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🧠 4. Local LLM inference and resource controls

### Default model

| Setting | Current configuration |
|---|---|
| Runtime | llama.cpp `llama-server.exe` |
| Model | Qwen2.5-0.5B-Instruct |
| Quantization | GGUF Q4_K_M |
| Expected model file | `qwen2.5-0.5b-instruct-q4_k_m.gguf` |
| Approximate model file size | 491 MB |
| Inference device | CPU |
| GPU offload | Disabled (`--n-gpu-layers 0`) |
| Server address | `127.0.0.1:8080` |
| Context size | 1,536 tokens |
| Prompt budget | Up to 1,150 estimated tokens |
| Maximum generated tokens | 160 |
| CPU threads | 3 |
| Batch size | 256 |
| Parallel server slots | 1 |
| Prompt caching | Enabled |

The server is started and stopped by LAX. On Windows, the process is assigned to a Job Object with kill-on-close behavior where supported, helping prevent an orphaned llama-server process from continuing to consume memory after the brain worker exits.

The application also monitors memory pressure and can prune short-term conversation context. The limits in `lax/config.toml` are runtime thresholds, not proof that every workload stays below them. Actual memory use depends on Windows background processes, the selected model, context length, optional ONNX models, and the number of active processes.

### Why a 0.5B quantized model?

A larger model can improve instruction following and conversation quality, but it also increases model memory, inference latency, and pressure on a 4 GB machine. Q4_K_M reduces the model's storage and memory footprint compared with full-precision weights. It does not remove the need for runtime memory for the KV cache, compute buffers, Python processes, audio models, and Windows itself.

The project documents larger optional models, but they are **not the configured default**. Benchmark them on the target laptop before changing the configuration. The 0.5B model is also a known quality limitation: prompt engineering can improve consistency, but cannot turn a small model into a larger reasoning model.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 💾 5. Memory and conversation context

LAX separates short-term conversational context from persistent memory.

### Short-term context

- A bounded in-memory deque stores recent user/assistant messages.
- The default is eight conversational turns.
- Before each inference request, the context builder estimates token usage.
- Older message pairs are removed when the prompt exceeds the configured budget.
- The system prompt and current user request are retained while old history is pruned.

### Long-term memory

The persistent memory layer uses **SQLite with FTS5 full-text search**.

The schema stores:
- Memory category and content.
- Importance score.
- Optional embedding bytes.
- Creation and last-access timestamps.
- Access count and soft-delete state.
- Chat history and emotion labels.

Retrieval starts with FTS5 candidates and ranks them using text-match order, decayed importance, access frequency, and optional semantic similarity. If the optional MiniLM int8 ONNX model and vocabulary are present, embeddings can contribute to retrieval. Without those files, the system can still use FTS5-based retrieval.

A background consolidation worker can summarize eligible chat history into longer-term memory after an idle interval. The GUI exposes memory listing, adding, editing, and deletion.

> [!WARNING]
> **Privacy:** the SQLite database lives under `data/` and should remain local. It may contain personal facts and conversation history.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🎭 6. Emotion and persona layer

The persona engine assembles the base system prompt, current conversational mood, relevant memory snippets, and response templates.

The emotion subsystem combines audio-derived signals (including MFCC, pitch, and energy features) with text sentiment when the corresponding optional model assets are available. The current speech-emotion classifier uses a compact NumPy `.npz` artifact; the optional text sentiment classifier uses an int8 ONNX model.

> [!NOTE]
> Emotion estimates are heuristic/model outputs and can be wrong. They are used as conversational context, not medical or psychological assessments.

The persona is configured to be warm, playful, affectionate, and supportive while remaining honest that LAX is software. The prompt rules discourage invented experiences, repeated greetings, manipulative behavior, and claims of being human.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🔐 7. Allowlisted desktop automation

Desktop automation is intentionally **rule-first and allowlist-based**. The automation registry attempts deterministic matching for common commands before considering a constrained structured LLM fallback.

Implemented action categories include:
- Set Windows master volume to a requested level.
- Increase or decrease master volume.
- Mute or unmute system audio.
- Open applications explicitly listed in `lax/automation/allowlist.json`.
- Open configured websites.
- Search selected local folders.
- Run explicitly configured scripts.
- Perform approved desktop actions such as taking a screenshot.

Safety controls include:
- Owner speaker verification for computer actions.
- Application, website, script, and desktop-action allowlists.
- Explicit confirmation for configured risky actions.
- A 15-second confirmation timeout.
- An audit log under `data/logs/`.

> [!IMPORTANT]
> The system does not expose unrestricted shell execution as a general-purpose action. To add a new application, register its exact target in the allowlist and add an intentional command mapping; do not accept arbitrary executable paths from model-generated text.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🎨 8. Desktop GUI and avatar

The main UI is built with Tkinter and Pillow. It includes:
- Conversation history and text input.
- Live partial ASR captions.
- A microphone activity indicator based on RMS level.
- Voice-enrollment/verification status.
- Mood and detected-emotion labels.
- A SQLite long-term memory manager.
- An animated avatar.

The avatar renderer prefers the owner-provided `lax/gui/assets/lax_avatar.gif` file and decodes frames incrementally to avoid retaining every full-resolution frame in memory. If the GIF is absent or invalid, the original seven-layer PNG renderer is used as a fallback.

Avatar artwork is an external asset, not generated by the Python application. The GIF used during local development is personal media and is not committed to the repository.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 📁 9. Repository layout

```text
LAX_AI/
├── lax/
│   ├── audio/          # Capture, VAD, wake word, ASR, TTS, speaker verification, playback
│   ├── automation/     # Intent registry, allowlist, audit logger, Windows tools
│   ├── brain/          # LLM client, prompt/persona, emotion, context management
│   │   └── prompts/    # System prompt, few-shot examples, response templates
│   ├── core/           # Configuration, IPC messages/queues, logging, state machine
│   ├── gui/            # Tkinter application and avatar renderer
│   ├── memory/         # SQLite schema, database, retrieval, consolidation
│   ├── scripts/        # Benchmarking, speaker enrollment, model/training utilities
│   ├── config.toml     # Runtime configuration
│   └── main.py         # Multiprocess application entry point
├── requirements.txt
├── requirements-train.txt
├── README.md
└── .gitignore
```

Runtime assets are intentionally kept outside source control:
- `models/`: GGUF, ONNX, VAD, ASR, KWS, speaker, and TTS model files.
- `data/`: logs, voiceprints, temporary enrollment audio, and SQLite memory.
- `.venv/`: local Python environment.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🚀 10. Setup and installation

### Requirements

- Windows 10/11, 64-bit.
- Python 3.11, 64-bit.
- A CPU-compatible llama.cpp Windows binary matching the processor's instruction-set support.
- Microphone and speakers/headphones.
- Sufficient disk space for the selected GGUF and speech models.

### Create the Python environment

Run from the repository root:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional training dependencies (only needed for the emotion-classifier training utility):

```bat
pip install -r requirements-train.txt
```

### Download model assets

Place model files at the paths configured in `lax/config.toml`. Model binaries are not stored in Git.

| Component | Required path |
|---|---|
| llama.cpp server | `models/llama/llama-server.exe` |
| Qwen2.5-0.5B Q4_K_M | `models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf` |
| Silero VAD | `models/sherpa/silero_vad.onnx` |
| Streaming Zipformer ASR | `models/sherpa/streaming-zipformer-en-20M/` |
| GigaSpeech KWS | `models/sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/` |
| WeSpeaker CAM++ | `models/sherpa/wespeaker_en_voxceleb_CAM++.onnx` |
| Piper VITS | `models/piper/en_US-amy-medium.onnx` |
| Piper tokens | `models/piper/tokens.txt` |
| eSpeak data | `models/piper/espeak-ng-data/` |
| English Piper lexicon | `models/piper/lexicon-en-us.txt` |

Model sources:
- Qwen2.5-0.5B-Instruct GGUF: [Hugging Face model file](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf)
- Sherpa-ONNX VAD, ASR, KWS, speaker, and Piper model releases: [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases)

> [!WARNING]
> **CPU compatibility matters:** the development laptop reports `AVX2 = NO`. Use a non-AVX2 llama.cpp build on that machine. An AVX2-only executable will not run on a CPU without AVX2 support.

### Generate the wake-word BPE keyword file

The keyword tokenization must match the KWS model vocabulary. From the repository root, with the virtual environment active:

```bat
echo LAX DADDYS HOME @LAX_DADDYS_HOME > models\sherpa\keywords_raw.txt
sherpa-onnx-cli text2token --tokens models\sherpa\sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01\tokens.txt --tokens-type bpe --bpe-model models\sherpa\sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01\bpe.model models\sherpa\keywords_raw.txt models\sherpa\keywords.txt
```

The runtime log should report initialization of the GigaSpeech KeywordSpotter with the configured wake phrase.

### Enroll the owner voice

```bat
python -m lax.scripts.enroll_speaker --phrases 5
```

Follow the prompts and speak clearly for each enrollment phrase. This creates `data/speaker/owner_embedding.npy`. Do not upload that file to GitHub.

### Run LAX

```bat
python -m lax.scripts.benchmark --check-only
python -m lax.main
```

The first command checks relevant machine/runtime information. The second starts the GUI and worker processes. To shut down cleanly, close the GUI or use the application's normal shutdown path.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🔧 11. Configuration reference

Most hardware and runtime settings are centralized in `lax/config.toml`.

| Section | Key settings |
|---|---|
| `[llm]` | Model path, server host/port, context size, prompt budget, CPU threads, batch size, output token limit |
| `[audio]` | Sample rate, frame duration, input/output device indices, barge-in, post-wake timeout |
| `[wakeword]` | Wake phrase, KWS model directory, encoder/decoder/joiner, BPE keyword file |
| `[speaker]` | Speaker model, owner embedding path, cosine threshold, enrollment phrase limits |
| `[asr]` | Zipformer model files, CPU threads, chunk interval |
| `[tts]` | Piper model, tokens, eSpeak data, sample rate, voice parameters |
| `[persona]` | Prompt location, mood defaults, teasing/romantic behavior, honesty setting |
| `[emotion]` | Optional classifier paths and fusion weights |
| `[memory]` | SQLite path, optional embedding model, history limit, retrieval count, consolidation interval |
| `[automation]` | Allowlist path, speaker verification, risky-action confirmation, file search bounds |
| `[gui]` | Window dimensions, frame rate, asset directory, avatar timing |

> [!CAUTION]
> Keep host binding at `127.0.0.1` for the local LLM server. The client validates this restriction to prevent accidentally exposing the inference server on a network interface.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 📊 12. Benchmarking and performance methodology

LAX is designed for constrained hardware, so performance should be measured on the actual target system rather than inferred from model file size.

Run:

```bat
python -m lax.scripts.benchmark --check-only
python -m lax.scripts.benchmark
```

Record at least:
- CPU model and instruction-set support (especially AVX2).
- Available RAM before starting LAX.
- Peak llama-server RSS.
- Total LAX process memory and system available memory.
- Time to first token (TTFT).
- Generation speed (tokens/second).
- Cold-start time and model initialization failures.
- Whether microphone capture, ASR, speaker verification, TTS, GUI, and automation remain responsive during inference.

> [!NOTE]
> No universal latency or memory result is claimed in this README. The values depend on the exact laptop, Windows background load, model build, and optional model assets. Earlier development logs showed memory pressure during some sessions, so profiling and reducing peak RAM remain active engineering concerns.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🚧 13. Current limitations

- **Small-model reasoning:** Qwen2.5-0.5B is intentionally compact and can produce repetitive or inaccurate conversational responses.
- **Speech recognition:** streaming ASR and wake-word detection can misrecognize accents, noisy speech, or a custom phrase.
- **Speaker verification:** short or acoustically different utterances may be rejected; voice matching is not operating-system authentication.
- **Pronunciation:** Piper may skip or mispronounce names and out-of-vocabulary words unless pronunciation entries are supplied.
- **Memory quality:** retrieval is relevance-ranked; not every statement is guaranteed to become a persistent memory.
- **Automation coverage:** only deterministic intents and configured allowlist targets can be executed. A new application or folder must be explicitly registered and tested.
- **Resource headroom:** a 4 GB Windows machine is tightly constrained. Optional ONNX models and heavy background applications can reduce available memory.

> [!NOTE]
> These constraints are documented so that the repository describes what is implemented and what still needs validation, rather than presenting development targets as measured results.

<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 🔒 14. Security and privacy

- The LLM server is bound to loopback (`127.0.0.1`).
- Desktop automation is restricted by an explicit allowlist.
- Risky actions can require a time-limited confirmation.
- Voiceprints, chat memory, temporary audio, logs, and model binaries are stored locally.
- The repository's `.gitignore` excludes `models/`, `data/`, virtual environments, local databases, NumPy voiceprint/weight files, and compiled Python artifacts.
- Do not commit personal voice recordings, `owner_embedding.npy`, SQLite memory databases, API credentials, or private logs.


<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 📌 15. Project status

LAX is an actively developed personal engineering project. Core local inference, worker-process orchestration, microphone capture, streaming ASR, speaker enrollment/verification, Piper TTS, SQLite memory, a Tkinter GUI, and allowlisted Windows actions are implemented. Individual features should still be validated on the machine where the project is run; the limitations above are part of the current engineering scope.

<div align="center">

**The main objective remains unchanged: build an AI system that fits the laptop I own, understand every layer of its runtime, and improve it without depending on cloud compute or paid APIs.**

</div>

<p align="right"><a href="#top">⬆️ back to top</a></p>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:00c6ff,100:7f52ff&height=3&section=header" width="100%" alt=""/>
</div>

## 📄 License

See [LICENSE](LICENSE).

<br/>

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=120&section=footer" width="100%" alt=""/>
</div>
