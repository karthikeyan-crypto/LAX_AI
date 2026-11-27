/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useState } from 'react';
import { Copy, Check, FileCode, Folder, Download, ExternalLink, Cpu, HardDrive, Terminal } from 'lucide-react';

interface PhaseGroup {
  phase: string;
  title: string;
  files: string[];
}

const PHASE_GROUPS: PhaseGroup[] = [
  {
    phase: 'Repository Root',
    title: 'README, Runtime/Train Requirements, License & Git Config',
    files: ['README.md', 'requirements.txt', 'requirements-train.txt', 'LICENSE', '.gitignore', '.gitattributes', 'lax/__init__.py'],
  },
  {
    phase: 'Phase 0',
    title: 'Hardware AVX2 & LLM Benchmark (Full History)',
    files: ['lax/scripts/benchmark.py'],
  },
  {
    phase: 'Phase 1',
    title: 'Core Skeleton, Config, Logging, State Machine & IPC',
    files: [
      'lax/config.toml',
      'lax/core/config.py',
      'lax/core/logging.py',
      'lax/core/state_machine.py',
      'lax/core/ipc.py',
    ],
  },
  {
    phase: 'Phase 2 & 3',
    title: 'llama-server Client & LAX Personality Engine',
    files: [
      'lax/brain/llm_client.py',
      'lax/brain/persona.py',
      'lax/brain/prompts/system_base.txt',
      'lax/brain/prompts/few_shot_examples.txt',
      'lax/brain/prompts/templates.txt',
    ],
  },
  {
    phase: 'Phase 4',
    title: 'SQLite3 + FTS5 Long-Term Memory & Idle Consolidation',
    files: [
      'lax/memory/schema.sql',
      'lax/memory/db.py',
      'lax/memory/retrieval.py',
      'lax/memory/consolidation.py',
    ],
  },
  {
    phase: 'Phase 5, 6, 8, 9 & 10',
    title: 'In-Process Piper TTS, ASR, VAD, Wake Word, Speaker & Barge-In',
    files: [
      'lax/audio/capture.py',
      'lax/audio/playback.py',
      'lax/audio/vad.py',
      'lax/audio/wakeword.py',
      'lax/audio/speaker.py',
      'lax/audio/asr.py',
      'lax/audio/tts.py',
      'lax/audio/barge_in.py',
      'lax/scripts/enroll_speaker.py',
    ],
  },
  {
    phase: 'Phase 7',
    title: 'Emotional & Conversational Context (4-Class .npz + WordPiece)',
    files: [
      'lax/brain/emotion.py',
      'lax/brain/context.py',
      'lax/scripts/train_emotion.py',
    ],
  },
  {
    phase: 'Phase 11',
    title: 'Desktop Automation (Allowlist, Exact Confirmation, 15s Timeout, Audit)',
    files: [
      'lax/automation/allowlist.json',
      'lax/automation/audit.py',
      'lax/automation/tools/__init__.py',
      'lax/automation/registry.py',
    ],
  },
  {
    phase: 'Phase 12',
    title: 'Layered PNG Animated Avatar & Tkinter Desktop GUI',
    files: ['lax/gui/avatar.py', 'lax/gui/app.py'],
  },
  {
    phase: 'Phase 13 & 14',
    title: 'Unsloth LoRA Fine-Tuning & Full Multiprocessing Integration',
    files: ['lax/scripts/persona_finetune.py', 'lax/main.py'],
  },
];

const OFFICIAL_MODEL_DOWNLOADS = [
  {
    component: 'llama.cpp CPU Server (AVX2 Windows x64)',
    targetPath: 'models/llama/llama-server.exe',
    size: '28.4 MB',
    url: 'https://github.com/ggml-org/llama.cpp/releases/download/b4792/llama-b4792-bin-win-avx2-x64.zip',
  },
  {
    component: 'Llama-3.2-1B-Instruct (Q4_K_M GGUF)',
    targetPath: 'models/llama/Llama-3.2-1B-Instruct-Q4_K_M.gguf',
    size: '808 MB',
    url: 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf',
  },
  {
    component: 'Qwen2.5-0.5B-Instruct (Q4_K_M GGUF)',
    targetPath: 'models/llama/qwen2.5-0.5b-instruct-q4_k_m.gguf',
    size: '491 MB',
    url: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf',
  },
  {
    component: 'Silero VAD v4 ONNX (sherpa-onnx)',
    targetPath: 'models/sherpa/silero_vad.onnx',
    size: '1.8 MB',
    url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx',
  },
  {
    component: 'Streaming Zipformer English ASR (int8 ONNX)',
    targetPath: 'models/sherpa/streaming-zipformer-en-20M/',
    size: '29.5 MB',
    url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2',
  },
  {
    component: 'English GigaSpeech Keyword Spotter ("Hey LAX" int8 ONNX)',
    targetPath: 'models/sherpa/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/',
    size: '14.4 MB',
    url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2',
  },
  {
    component: 'WeSpeaker English VoxCeleb CAM++ Speaker Verification ONNX',
    targetPath: 'models/sherpa/wespeaker_en_voxceleb_CAM++.onnx',
    size: '29.3 MB',
    url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx',
  },
  {
    component: 'sherpa-onnx In-Process Piper VITS Package (en_US-amy-medium.onnx + tokens.txt + espeak-ng-data)',
    targetPath: 'models/piper/ (en_US-amy-medium.onnx, tokens.txt, espeak-ng-data/)',
    size: '64.5 MB',
    url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-medium.tar.bz2',
  },
  {
    component: 'Optional MiniLM-L6-v2 int8 ONNX Memory Reranker',
    targetPath: 'models/memory/all-MiniLM-L6-v2-int8.onnx',
    size: '23.0 MB',
    url: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx',
  },
  {
    component: 'Optional DistilBERT SST-2 int8 ONNX Text Sentiment Classifier',
    targetPath: 'models/emotion/text_sentiment_int8.onnx',
    size: '67.0 MB',
    url: 'https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/resolve/main/onnx/model_quantized.onnx',
  },
];

export default function App() {
  const [files, setFiles] = useState<Record<string, string>>({});
  const [selectedFile, setSelectedFile] = useState<string>('lax/main.py');
  const [copied, setCopied] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<'code' | 'downloads' | 'cli'>('code');

  useEffect(() => {
    fetch('/api/lax/files')
      .then((r) => r.json())
      .then((data) => {
        if (data && data.files) {
          setFiles(data.files);
        }
      })
      .catch(() => {});
  }, []);

  const currentContent = files[selectedFile] || 'Loading file from workspace...';

  const handleCopyCurrent = () => {
    navigator.clipboard.writeText(currentContent);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadFile = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename.replace(/\//g, '_');
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <header className="flex items-center justify-between gap-8 px-6 py-4 border-b border-slate-800 bg-slate-900">
        <span className="text-lg font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0">
          LAX — Local AI eXperience (Phases 0–14)
        </span>
        <nav className="flex items-center gap-6 text-sm font-medium text-slate-400">
          <button
            onClick={() => setActiveTab('code')}
            className={`hover:text-slate-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'code' ? 'text-slate-100 underline underline-offset-4' : ''
            }`}
          >
            Source Tree (35 Files)
          </button>
          <button
            onClick={() => setActiveTab('downloads')}
            className={`hover:text-slate-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'downloads' ? 'text-slate-100 underline underline-offset-4' : ''
            }`}
          >
            Official Model URLs
          </button>
          <button
            onClick={() => setActiveTab('cli')}
            className={`hover:text-slate-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'cli' ? 'text-slate-100 underline underline-offset-4' : ''
            }`}
          >
            Windows 10/11 Setup &amp; Run
          </button>
        </nav>
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={handleCopyCurrent}
            className="flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-950 bg-slate-100 rounded-lg hover:bg-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied File' : 'Copy Current File'}
          </button>
        </div>
      </header>

      {activeTab === 'code' && (
        <div className="flex-1 flex overflow-hidden">
          <aside className="w-80 border-r border-slate-800 bg-slate-900/60 overflow-y-auto p-4 space-y-5 shrink-0">
            {PHASE_GROUPS.map((group) => (
              <div key={group.phase} className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                  <Folder className="w-3.5 h-3.5 text-slate-500" />
                  <span>
                    {group.phase}: {group.title}
                  </span>
                </div>
                <div className="space-y-0.5 pl-2">
                  {group.files.map((file) => {
                    const isSelected = file === selectedFile;
                    return (
                      <button
                        key={file}
                        onClick={() => setSelectedFile(file)}
                        className={`w-full text-left px-2.5 py-1.5 rounded-md text-xs font-mono transition-colors flex items-center gap-2 cursor-pointer ${
                          isSelected
                            ? 'bg-slate-800 text-slate-100 font-medium'
                            : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
                        }`}
                      >
                        <FileCode className="w-3.5 h-3.5 shrink-0 text-slate-500" />
                        <span className="truncate">{file}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </aside>

          <main className="flex-1 flex flex-col overflow-hidden bg-slate-950">
            <div className="flex items-center justify-between px-6 py-3 border-b border-slate-800 bg-slate-900/40">
              <div className="flex items-center gap-3">
                <span className="font-mono text-sm font-semibold text-slate-100">{selectedFile}</span>
                <span className="text-xs text-slate-500">·</span>
                <span className="text-xs text-slate-400 font-mono tabular-nums">
                  {currentContent.split('\n').length} lines
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => handleDownloadFile(selectedFile, currentContent)}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 rounded-md hover:bg-slate-700 transition-colors cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download File
                </button>
                <button
                  onClick={handleCopyCurrent}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 rounded-md hover:bg-slate-700 transition-colors cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
              </div>
            </div>
            <pre className="flex-1 p-6 text-xs font-mono text-slate-200 overflow-auto leading-relaxed">
              <code>{currentContent}</code>
            </pre>
          </main>
        </div>
      )}

      {activeTab === 'downloads' && (
        <main className="max-w-6xl mx-auto px-6 py-8 space-y-6">
          <div className="space-y-1">
            <h1 className="text-xl font-bold text-slate-100">
              Official Offline Binary &amp; int8 ONNX Model URLs (Section 1 Approval Table)
            </h1>
            <p className="text-xs text-slate-400">
              LAX performs zero runtime network requests. Download these free, open-source binaries and models into
              your local <code className="text-slate-200">models/</code> directory on Windows:
            </p>
          </div>

          <div className="overflow-x-auto border border-slate-800 rounded-lg">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-900 text-xs text-slate-400">
                  <th className="py-3 px-4 font-medium">Component</th>
                  <th className="py-3 px-4 font-medium">Local Path</th>
                  <th className="py-3 px-4 font-medium text-right">Size</th>
                  <th className="py-3 px-4 font-medium">Official Download URL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 text-xs">
                {OFFICIAL_MODEL_DOWNLOADS.map((m) => (
                  <tr key={m.targetPath} className="hover:bg-slate-900/40">
                    <td className="py-3 px-4 font-medium text-slate-200">{m.component}</td>
                    <td className="py-3 px-4 font-mono text-slate-300">{m.targetPath}</td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-200 whitespace-nowrap">
                      {m.size}
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-400 break-all">
                      <a
                        href={m.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-slate-300 hover:text-white underline underline-offset-2"
                      >
                        {m.url}
                        <ExternalLink className="w-3 h-3 shrink-0" />
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </main>
      )}

      {activeTab === 'cli' && (
        <main className="max-w-5xl mx-auto px-6 py-8 space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Total RAM Target</span>
                <HardDrive className="w-4 h-4 text-slate-400" />
              </div>
              <div className="text-lg font-bold font-mono tabular-nums text-slate-100">&lt; 1.50 GB</div>
              <p className="text-xs text-slate-400 mt-1">
                Enforced by <code className="text-slate-300">LaxConfig.check_memory_health()</code> via psutil.
              </p>
            </div>
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Multiprocessing Architecture</span>
                <Cpu className="w-4 h-4 text-slate-400" />
              </div>
              <div className="text-lg font-bold font-mono tabular-nums text-slate-100">3 Child + Main GUI</div>
              <p className="text-xs text-slate-400 mt-1">
                LAX-Audio, LAX-Speech, LAX-Brain, and Main Tkinter GUI connected via <code className="text-slate-300">IpcBus</code>.
              </p>
            </div>
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Approved Libraries Only</span>
                <Terminal className="w-4 h-4 text-slate-400" />
              </div>
              <div className="text-lg font-bold font-mono tabular-nums text-slate-100">Python 3.11 64-bit</div>
              <p className="text-xs text-slate-400 mt-1">
                Zero PyTorch at runtime; int8 ONNX via sherpa-onnx + onnxruntime.
              </p>
            </div>
          </div>

          <div className="p-5 border border-slate-800 rounded-lg bg-slate-900 font-mono text-xs text-slate-200 space-y-3 overflow-x-auto">
            <div className="text-slate-400">
              # 1. Install only the Section 4 approved Python libraries in a local Windows virtual environment:
            </div>
            <div>python -m venv .venv</div>
            <div>.venv\Scripts\activate</div>
            <div>
              pip install -r requirements.txt
            </div>

            <div className="text-slate-400 pt-2"># 2. Run Phase 0 CPU AVX2 &amp; LLM Benchmark:</div>
            <div>python -m lax.scripts.benchmark --check-only</div>

            <div className="text-slate-400 pt-2">
              # 3. Run Phase 9 Speaker Enrollment (5-10 phrases; temporary WAVs deleted automatically):
            </div>
            <div>python -m lax.scripts.enroll_speaker --phrases 5</div>

            <div className="text-slate-400 pt-2">
              # 4. Launch Full LAX Windows Desktop Companion (Phase 14):
            </div>
            <div>python -m lax.main</div>
          </div>
        </main>
      )}
    </div>
  );
}
