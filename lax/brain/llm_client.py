"""Local llama-server (llama.cpp) HTTP client with Win32 Job Object lifecycle binding, prompt caching, UTF-8 sentence streaming, fragment merging, emoji stripping, and JSON schema grammar."""

from __future__ import annotations

import ctypes
import json
import logging
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, IO, Iterator

import requests

from lax.core.config import LaxConfig

# Split on sentence-ending punctuation, avoiding splitting right after "..." ellipsis
SENTENCE_SPLIT_RE = re.compile(r"(?<!\.\.)(?<=[.!?])\s+")

# Strip emojis / pictographs before sending text to Piper TTS while allowing normal ASCII + Latin punctuation
EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)

TOOL_CALL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "args": {"type": "object"},
    },
    "required": ["tool", "args"],
    "additionalProperties": False,
}


def sanitize_for_tts(text: str) -> str:
    """Strip emojis and normalize whitespace before passing a sentence to Piper TTS."""
    no_emoji = EMOJI_STRIP_RE.sub("", text)
    return re.sub(r"\s+", " ", no_emoji).strip()


def _bind_process_to_win32_kill_on_close_job(proc: subprocess.Popen[bytes], logger: logging.Logger) -> int | None:
    """Bind a child process on Windows to a Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000).

    Guarantees that if LAX-Brain is force-terminated via p.terminate(), the Windows kernel automatically
    terminates llama-server.exe so it never leaks ~900 MB of RAM.
    """
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        job_handle = kernel32.CreateJobObjectW(None, None)
        if not job_handle:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
        info.BasicLimitInformation.LimitFlags = 0x00002000
        # JobObjectExtendedLimitInformation = 9
        res = kernel32.SetInformationJobObject(
            job_handle,
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not res:
            kernel32.CloseHandle(job_handle)
            return None

        proc_handle = int(proc._handle)  # type: ignore[attr-defined]
        if not kernel32.AssignProcessToJobObject(job_handle, proc_handle):
            kernel32.CloseHandle(job_handle)
            return None

        logger.info("Bound llama-server (PID=%d) to Win32 Kill-On-Close Job Object.", proc.pid)
        return int(job_handle)
    except Exception as exc:
        logger.warning("Could not bind llama-server to Win32 Job Object: %s", exc)
        return None


class LlamaServerClient:
    """Manages the local llama-server process and streams UTF-8 responses over 127.0.0.1."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self._proc: subprocess.Popen[bytes] | None = None
        self._job_handle: int | None = None
        self._log_fp: IO[bytes] | None = None
        self._cancel_event = threading.Event()
        self._active_resp: requests.Response | None = None
        self._resp_lock = threading.Lock()
        self._session = requests.Session()
        self.min_sentence_chars: int = int(self.config.get("llm", "min_sentence_chars", 18))
        self.min_sentence_words: int = int(self.config.get("llm", "min_sentence_words", 3))

        host: str = str(self.config.get("llm", "host", "127.0.0.1"))
        port: int = int(self.config.get("llm", "port", 8080))
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("LAX must run 100% offline. llama-server host must be 127.0.0.1.")
        self.base_url: str = f"http://{host}:{port}"

    def start_server(self) -> bool:
        """Launch llama-server.exe redirecting stderr to a log file so OS pipe buffers never deadlock."""
        if self.is_healthy():
            self.logger.info("llama-server is already running at %s", self.base_url)
            return True

        server_bin: Path = self.config.resolve_path(
            self.config.get("llm", "server_binary", "models/llama/llama-server.exe")
        )
        model_path: Path = self.config.resolve_path(
            self.config.get("llm", "model_path", "models/llama/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
        )

        if not server_bin.is_file() or not model_path.is_file():
            self.logger.warning(
                "llama-server binary (%s) or GGUF model (%s) not found on disk yet.",
                server_bin,
                model_path,
            )
            return False

        host: str = str(self.config.get("llm", "host", "127.0.0.1"))
        port: int = int(self.config.get("llm", "port", 8080))
        ctx_size: int = int(self.config.get("llm", "ctx_size", 1536))
        threads: int = int(self.config.get("llm", "threads", 3))
        batch_size: int = int(self.config.get("llm", "batch_size", 256))

        log_dir: Path = self.config.resolve_path(self.config.get("app", "log_dir", "data/logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        server_log_path: Path = log_dir / "llama_server.log"
        self._log_fp = server_log_path.open("ab")

        cmd: list[str] = [
            str(server_bin),
            "--model",
            str(model_path),
            "--host",
            host,
            "--port",
            str(port),
            "--ctx-size",
            str(ctx_size),
            "--parallel",
            "1",
            "--threads",
            str(threads),
            "--batch-size",
            str(batch_size),
            "--n-gpu-layers",
            "0",
        ]

        self.logger.info("Starting llama-server (logging to %s): %s", server_log_path, " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._log_fp,
        )
        self._job_handle = _bind_process_to_win32_kill_on_close_job(self._proc, self.logger)

        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self.logger.error("llama-server exited prematurely. Check %s", server_log_path)
                return False
            if self.is_healthy():
                self.logger.info("llama-server ready at %s", self.base_url)
                return True
            time.sleep(0.25)

        self.logger.error("Timed out waiting for llama-server readiness.")
        return False

    def stop_server(self) -> None:
        """Stop the managed llama-server subprocess and close its log file cleanly."""
        self.cancel_generation()
        if self._proc and self._proc.poll() is None:
            self.logger.info("Stopping llama-server process (PID %d)...", self._proc.pid)
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._job_handle is not None and sys.platform == "win32" and hasattr(ctypes, "windll"):
            try:
                ctypes.windll.kernel32.CloseHandle(self._job_handle)  # type: ignore[attr-defined]
            except Exception:
                pass
            self._job_handle = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    def is_healthy(self) -> bool:
        """Check whether llama-server /health returns 200 OK."""
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=1.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def cancel_generation(self) -> None:
        """Signal any active streaming generation to abort immediately and close active HTTP socket."""
        self._cancel_event.set()
        with self._resp_lock:
            if self._active_resp is not None:
                try:
                    self._active_resp.close()
                except Exception:
                    pass

    def stream_chat_sentences(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream UTF-8 LLM tokens, merge short fragments (like 'Wait... really?'), and yield clean sentences."""
        self._cancel_event.clear()
        url = f"{self.base_url}/v1/chat/completions"

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": (
                temperature if temperature is not None else float(self.config.get("llm", "temperature", 0.72))
            ),
            "top_p": float(self.config.get("llm", "top_p", 0.9)),
            "max_tokens": max_tokens if max_tokens is not None else int(self.config.get("llm", "max_tokens", 160)),
            "stream": True,
            "cache_prompt": bool(self.config.get("llm", "cache_prompt", True)),
        }

        timeout_s: float = float(self.config.get("llm", "request_timeout_s", 45.0))
        buffer: str = ""
        pending_fragment: str = ""

        try:
            with self._session.post(url, json=payload, stream=True, timeout=timeout_s) as resp:
                resp.encoding = "utf-8"
                with self._resp_lock:
                    self._active_resp = resp
                resp.raise_for_status()

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if self._cancel_event.is_set():
                        self.logger.info("LLM streaming cancelled mid-reply via barge-in.")
                        return

                    if not raw_line:
                        continue
                    line = raw_line.strip() if isinstance(raw_line, str) else raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    token_text: str = choices[0].get("delta", {}).get("content") or ""
                    if not token_text:
                        continue

                    buffer += token_text
                    parts = SENTENCE_SPLIT_RE.split(buffer)
                    if len(parts) > 1:
                        for candidate in parts[:-1]:
                            piece = candidate.strip()
                            if not piece:
                                continue
                            combined = f"{pending_fragment} {piece}".strip() if pending_fragment else piece
                            # Merge short fragments like "Wait..." with the following clause ("really?")
                            if (
                                combined.endswith("...")
                                or len(combined) < self.min_sentence_chars
                                or len(combined.split()) < self.min_sentence_words
                            ):
                                pending_fragment = combined
                            else:
                                pending_fragment = ""
                                yield combined
                        buffer = parts[-1]

            if not self._cancel_event.is_set():
                tail = f"{pending_fragment} {buffer}".strip() if pending_fragment else buffer.strip()
                if tail:
                    yield tail

        except Exception as exc:
            if self._cancel_event.is_set():
                self.logger.info("LLM socket closed during barge-in cancel.")
                return
            self.logger.error("llama-server streaming error: %s", exc)
            yield "I'm having trouble connecting to my local language server right now."
        finally:
            with self._resp_lock:
                self._active_resp = None

    def generate_structured_tool_call(
        self,
        system_prompt: str,
        user_text: str,
    ) -> dict[str, Any] | None:
        """Request a grammar/JSON-schema constrained tool call from llama-server."""
        url = f"{self.base_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.1,
            "max_tokens": 96,
            "stream": False,
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "tool_call",
                    "strict": True,
                    "schema": TOOL_CALL_JSON_SCHEMA,
                },
            },
        }
        try:
            resp = self._session.post(url, json=payload, timeout=15.0)
            resp.encoding = "utf-8"
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "tool" in parsed and "args" in parsed:
                return parsed
        except Exception as exc:
            self.logger.warning("Structured tool call generation failed: %s", exc)
        return None
