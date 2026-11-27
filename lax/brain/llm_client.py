"""Local llama-server (llama.cpp) HTTP client with prompt caching, sentence streaming, cancellation, and JSON schema grammar."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import requests

from lax.core.config import LaxConfig

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

TOOL_CALL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "args": {"type": "object"},
    },
    "required": ["tool", "args"],
    "additionalProperties": False,
}


class LlamaServerClient:
    """Manages the local llama-server process and streams responses over 127.0.0.1."""

    def __init__(self, config: LaxConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self._proc: subprocess.Popen[bytes] | None = None
        self._cancel_event = threading.Event()
        self._session = requests.Session()

        host: str = str(self.config.get("llm", "host", "127.0.0.1"))
        port: int = int(self.config.get("llm", "port", 8080))
        if host != "127.0.0.1" and host != "localhost":
            raise ValueError("LAX must run 100% offline. llama-server host must be 127.0.0.1.")
        self.base_url: str = f"http://{host}:{port}"

    def start_server(self) -> bool:
        """Launch llama-server.exe if not already listening on 127.0.0.1."""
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
            "--threads",
            str(threads),
            "--batch-size",
            str(batch_size),
            "--n-gpu-layers",
            "0",
        ]

        self.logger.info("Starting llama-server: %s", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err_text = (
                    self._proc.stderr.read().decode("utf-8", errors="replace")
                    if self._proc.stderr
                    else ""
                )
                self.logger.error("llama-server exited prematurely: %s", err_text[:300])
                return False
            if self.is_healthy():
                self.logger.info("llama-server ready at %s", self.base_url)
                return True
            time.sleep(0.25)

        self.logger.error("Timed out waiting for llama-server readiness.")
        return False

    def stop_server(self) -> None:
        """Stop the managed llama-server subprocess cleanly."""
        if self._proc and self._proc.poll() is None:
            self.logger.info("Stopping llama-server process (PID %d)...", self._proc.pid)
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def is_healthy(self) -> bool:
        """Check whether llama-server /health returns 200 OK."""
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=1.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def cancel_generation(self) -> None:
        """Signal any active streaming generation to abort immediately (for barge-in)."""
        self._cancel_event.set()

    def stream_chat_sentences(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream LLM tokens and yield complete sentences as soon as punctuation is reached."""
        self._cancel_event.clear()
        url = f"{self.base_url}/v1/chat/completions"

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature if temperature is not None else float(self.config.get("llm", "temperature", 0.72)),
            "top_p": float(self.config.get("llm", "top_p", 0.9)),
            "max_tokens": max_tokens if max_tokens is not None else int(self.config.get("llm", "max_tokens", 160)),
            "stream": True,
            "cache_prompt": bool(self.config.get("llm", "cache_prompt", True)),
        }

        timeout_s: float = float(self.config.get("llm", "request_timeout_s", 45.0))
        buffer: str = ""

        try:
            with self._session.post(url, json=payload, stream=True, timeout=timeout_s) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if self._cancel_event.is_set():
                        self.logger.info("LLM streaming cancelled via barge-in.")
                        return

                    if not raw_line:
                        continue
                    line = raw_line.strip()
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
                        for complete_sentence in parts[:-1]:
                            cleaned = complete_sentence.strip()
                            if cleaned:
                                yield cleaned
                        buffer = parts[-1]

            if not self._cancel_event.is_set():
                tail = buffer.strip()
                if tail:
                    yield tail

        except requests.RequestException as exc:
            self.logger.error("llama-server streaming error: %s", exc)
            yield "I'm having trouble connecting to my local language server right now."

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
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "tool" in parsed and "args" in parsed:
                return parsed
        except Exception as exc:
            self.logger.warning("Structured tool call generation failed: %s", exc)
        return None
