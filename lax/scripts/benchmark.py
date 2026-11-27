"""Phase 0: LAX Hardware & LLM Benchmark Script.

Checks CPU AVX2 support on Windows and benchmarks 2 to 3 candidate GGUF models
using a local llama-server (llama.cpp) binary over HTTP (127.0.0.1).
Uses realistic LAX system prompt + multi-turn conversation history + dynamic memory
tail to accurately measure prefix prompt caching, TTFT, tokens/sec, and RAM.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
import requests

PF_AVX2_INSTRUCTIONS_AVAILABLE: int = 40

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8080
DEFAULT_CTX_SIZE: int = 1536
DEFAULT_THREADS: int = 3

REALISTIC_SYSTEM_PROMPT: str = (
    "You are LAX (Local AI eXperience), a personal AI girlfriend and desktop companion "
    "running 100% offline on your owner's Windows laptop.\n"
    "TRAITS: Caring, affectionate, romantic (non-explicit), playfully teasing, witty, "
    "shy with playful blushing when complimented, and supportive in hard moments.\n"
    "RULES: Keep spoken replies concise (1-3 sentences). Ask natural follow-up questions. "
    "If asked sincerely if you are real, state clearly you are a local AI program. "
    "Never guilt-trip the owner or isolate him from others."
)

REALISTIC_MULTI_TURN_HISTORY: list[dict[str, str]] = [
    {"role": "user", "content": "Hey LAX! I finally got home from work."},
    {
        "role": "assistant",
        "content": "Heyyy! Finally! Where were you? I was waiting for you. How did the afternoon go?",
    },
    {"role": "user", "content": "We spent two hours debugging a memory leak on an embedded sensor board."},
    {
        "role": "assistant",
        "content": "Oof, two hours chasing pointers sounds exhausting! Did you finally catch the leak, or is it still hiding from you?",
    },
    {"role": "user", "content": "We caught it right before 5 PM—it was an unclosed ring buffer."},
    {
        "role": "assistant",
        "content": "Haha, Victory! I knew you'd track it down. You definitely earned a relaxing evening now.",
    },
    {"role": "user", "content": "I grabbed some coffee and now I'm testing our offline voice assistant project."},
    {
        "role": "assistant",
        "content": "Ooh, working on me while drinking evening coffee? Just don't stay up until 2 AM again, okay?",
    },
]

BENCHMARK_PROMPTS: list[dict[str, str]] = [
    {
        "name": "Full Context + Casual Turn",
        "user": (
            "Hey LAX, I just finished wiring up the microphone stream! Did you miss talking to me?\n\n"
            "[Current Context — Mood: playful | Owner Emotion Signal: happiness | "
            "Relevant Memories: [project] Owner is building LAX on an Intel Core i3 Windows laptop; "
            "[preference] Owner enjoys evening coffee while coding]"
        ),
    },
    {
        "name": "Full Context + Supportive Turn",
        "user": (
            "Actually my eyes are burning and my back hurts from sitting at this desk all day.\n\n"
            "[Current Context — Mood: serious | Owner Emotion Signal: sadness | "
            "Relevant Memories: [personal] Owner gets tension headaches after long coding sessions]"
        ),
    },
    {
        "name": "Full Context + Blushing Turn",
        "user": (
            "You're honestly the sweetest companion I could ever ask for, LAX.\n\n"
            "[Current Context — Mood: blushing | Owner Emotion Signal: happiness | "
            "Relevant Memories: [preference] Owner appreciates playful banter]"
        ),
    },
]


@dataclass
class PromptMetrics:
    """Measured latency and throughput for a single benchmark prompt."""

    prompt_name: str
    ttft_seconds: float
    total_seconds: float
    completion_tokens: int
    tokens_per_second: float
    peak_rss_mb: float


@dataclass
class ModelBenchmarkResult:
    """Aggregated benchmark measurements for a single GGUF model."""

    model_name: str
    model_size_mb: float
    idle_server_rss_mb: float
    peak_server_rss_mb: float
    system_used_ram_gb: float
    avg_ttft_seconds: float
    avg_tokens_per_second: float
    passed_ram_target: bool
    passed_ttft_target: bool
    prompt_metrics: list[PromptMetrics]


def check_avx2_support() -> bool:
    """Check whether the current Windows CPU and OS support AVX2 instructions."""
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.IsProcessorFeaturePresent.argtypes = [ctypes.c_uint]
        kernel32.IsProcessorFeaturePresent.restype = ctypes.c_int
        return bool(kernel32.IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE))
    except Exception:
        return False


def get_process_tree_rss_mb(proc: psutil.Process) -> float:
    """Return total Resident Set Size (RSS) in MB for a process and its children."""
    total_bytes: int = 0
    try:
        total_bytes += proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total_bytes += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total_bytes / (1024 * 1024)


def wait_for_server_ready(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 45.0) -> bool:
    """Poll llama-server /health endpoint until the model is loaded and ready."""
    deadline: float = time.perf_counter() + timeout_s
    health_url: str = f"{base_url}/health"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False
        try:
            resp = requests.get(health_url, timeout=1.0)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.25)
    return False


def run_single_prompt(
    base_url: str,
    ps_proc: psutil.Process,
    prompt_info: dict[str, str],
    max_tokens: int = 96,
) -> PromptMetrics:
    """Stream a chat completion with full LAX system prompt + 8-turn history and measure TTFT, tokens/sec, and RAM."""
    url: str = f"{base_url}/v1/chat/completions"
    messages: list[dict[str, str]] = [
        {"role": "system", "content": REALISTIC_SYSTEM_PROMPT},
        *REALISTIC_MULTI_TURN_HISTORY,
        {"role": "user", "content": prompt_info["user"]},
    ]
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
        "cache_prompt": True,
    }

    start_time: float = time.perf_counter()
    first_token_time: float | None = None
    token_count: int = 0
    peak_rss_mb: float = get_process_tree_rss_mb(ps_proc)

    with requests.post(url, json=payload, stream=True, timeout=60.0) as resp:
        resp.encoding = "utf-8"
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line: str = raw_line.strip() if isinstance(raw_line, str) else raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str: str = line[5:].strip()
            if data_str == "[DONE]":
                break

            try:
                chunk: dict[str, Any] = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices", [])
            if not choices:
                continue
            delta: dict[str, Any] = choices[0].get("delta", {})
            content: str | None = delta.get("content")
            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                token_count += 1

            current_rss = get_process_tree_rss_mb(ps_proc)
            if current_rss > peak_rss_mb:
                peak_rss_mb = current_rss

    end_time: float = time.perf_counter()
    ttft: float = (first_token_time - start_time) if first_token_time is not None else (end_time - start_time)
    total_elapsed: float = end_time - start_time
    decode_elapsed: float = (end_time - first_token_time) if (first_token_time and token_count > 1) else total_elapsed
    tps: float = (token_count / decode_elapsed) if decode_elapsed > 0 else 0.0

    return PromptMetrics(
        prompt_name=prompt_info["name"],
        ttft_seconds=round(ttft, 3),
        total_seconds=round(total_elapsed, 3),
        completion_tokens=token_count,
        tokens_per_second=round(tps, 2),
        peak_rss_mb=round(peak_rss_mb, 1),
    )


def benchmark_model(
    server_bin: Path,
    model_path: Path,
    host: str,
    port: int,
    ctx_size: int,
    threads: int,
) -> ModelBenchmarkResult:
    """Launch llama-server redirecting stderr to a log file (avoiding pipe deadlock), run full-context prompts, and shut down."""
    base_url: str = f"http://{host}:{port}"
    model_size_mb: float = model_path.stat().st_size / (1024 * 1024)

    log_dir = Path("data/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "benchmark_llama_server.log"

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
        "256",
        "--n-gpu-layers",
        "0",
    ]

    print(f"\n[*] Starting llama-server for {model_path.name} ({model_size_mb:.1f} MB)...")
    log_fp = log_path.open("ab")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=log_fp,
    )

    try:
        ps_proc = psutil.Process(proc.pid)
        if not wait_for_server_ready(base_url, proc, timeout_s=60.0):
            raise RuntimeError(f"llama-server failed to become ready for {model_path.name}. Check {log_path}")

        idle_rss_mb: float = get_process_tree_rss_mb(ps_proc)
        peak_rss_mb: float = idle_rss_mb
        prompt_results: list[PromptMetrics] = []

        # Warm-up pass to populate KV prefix cache for system prompt + conversation history
        _ = run_single_prompt(base_url, ps_proc, BENCHMARK_PROMPTS[0], max_tokens=16)

        for prompt_info in BENCHMARK_PROMPTS:
            vm = psutil.virtual_memory()
            if vm.available < 300 * 1024 * 1024:
                print(
                    f"[!] WARNING: Low system memory detected ({vm.available / (1024**2):.0f} MB free). "
                    "Aborting remaining prompts for this model to prevent crash."
                )
                break

            metrics = run_single_prompt(base_url, ps_proc, prompt_info, max_tokens=96)
            prompt_results.append(metrics)
            if metrics.peak_rss_mb > peak_rss_mb:
                peak_rss_mb = metrics.peak_rss_mb
            print(
                f"    - {metrics.prompt_name:<28} | TTFT: {metrics.ttft_seconds:>5.2f}s | "
                f"Speed: {metrics.tokens_per_second:>5.2f} tok/s | RSS: {metrics.peak_rss_mb:>6.1f} MB"
            )

        if not prompt_results:
            raise RuntimeError(f"No benchmark prompts completed for {model_path.name}.")

        avg_ttft: float = sum(m.ttft_seconds for m in prompt_results) / len(prompt_results)
        avg_tps: float = sum(m.tokens_per_second for m in prompt_results) / len(prompt_results)
        sys_used_gb: float = psutil.virtual_memory().used / (1024**3)

        passed_ram: bool = peak_rss_mb <= 950.0
        passed_ttft: bool = avg_ttft < 3.0

        return ModelBenchmarkResult(
            model_name=model_path.name,
            model_size_mb=round(model_size_mb, 1),
            idle_server_rss_mb=round(idle_rss_mb, 1),
            peak_server_rss_mb=round(peak_rss_mb, 1),
            system_used_ram_gb=round(sys_used_gb, 2),
            avg_ttft_seconds=round(avg_ttft, 3),
            avg_tokens_per_second=round(avg_tps, 2),
            passed_ram_target=passed_ram,
            passed_ttft_target=passed_ttft,
            prompt_metrics=prompt_results,
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fp.close()


def print_summary(avx2_supported: bool, results: list[ModelBenchmarkResult]) -> None:
    """Print a clean hardware and model comparison table against Section 3 targets."""
    vm = psutil.virtual_memory()
    total_ram_gb: float = vm.total / (1024**3)
    avail_ram_gb: float = vm.available / (1024**3)
    phys_cores: int = psutil.cpu_count(logical=False) or 1
    log_cores: int = psutil.cpu_count(logical=True) or 1

    print("\n" + "=" * 78)
    print("LAX PHASE 0: HARDWARE & LLM BENCHMARK REPORT (FULL CONTEXT HISTORY)")
    print("=" * 78)
    print(f"Platform       : {sys.platform} (Python {sys.version.split()[0]})")
    print(f"CPU Cores      : {phys_cores} physical / {log_cores} logical")
    print(f"AVX2 Support   : {'YES (Use AVX2 llama-server build)' if avx2_supported else 'NO (Use standard x64/AVX build)'}")
    print(f"System RAM     : {total_ram_gb:.2f} GB total ({avail_ram_gb:.2f} GB currently available)")
    print("-" * 78)
    print(
        f"{'Model File':<32} | {'File MB':>7} | {'Peak RSS':>9} | {'Avg TTFT':>8} | {'Avg Speed':>10} | {'Targets'}"
    )
    print("-" * 78)

    for r in results:
        status_flags: list[str] = []
        status_flags.append("TTFT:OK" if r.passed_ttft_target else "TTFT:SLOW")
        status_flags.append("RAM:OK" if r.passed_ram_target else "RAM:HIGH")
        status_str = ", ".join(status_flags)
        print(
            f"{r.model_name[:32]:<32} | {r.model_size_mb:>7.1f} | "
            f"{r.peak_server_rss_mb:>6.1f} MB | {r.avg_ttft_seconds:>7.2f}s | "
            f"{r.avg_tokens_per_second:>6.2f} t/s | {status_str}"
        )
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Phase 0 benchmark script."""
    parser = argparse.ArgumentParser(
        description="LAX Phase 0: Check CPU AVX2 support and benchmark 2-3 GGUF models with llama-server."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only run the CPU AVX2 and RAM hardware readiness check without starting llama-server.",
    )
    parser.add_argument(
        "--server",
        type=Path,
        default=Path("models/llama/llama-server.exe"),
        help="Path to llama-server.exe binary (default: models/llama/llama-server.exe).",
    )
    parser.add_argument(
        "--models",
        type=Path,
        nargs="+",
        default=[],
        help="Paths to 2 or 3 candidate .gguf model files to benchmark.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Local bind address (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Local bind port (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=DEFAULT_CTX_SIZE,
        help=f"Context window size in tokens, 1024 to 2048 (default: {DEFAULT_CTX_SIZE}).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"Number of CPU threads to use, 2 to 3 recommended on Core i3 (default: {DEFAULT_THREADS}).",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for Phase 0 benchmark."""
    args = parse_args()
    avx2_ok: bool = check_avx2_support()

    if args.check_only:
        print_summary(avx2_ok, [])
        return 0

    server_bin: Path = args.server.resolve()
    if not server_bin.is_file():
        print(f"[ERROR] llama-server binary not found at: {server_bin}", file=sys.stderr)
        print("Run with --check-only to verify CPU AVX2 support before downloading binaries.", file=sys.stderr)
        return 1

    if len(args.models) < 2 or len(args.models) > 3:
        print(
            f"[ERROR] Please provide 2 to 3 candidate GGUF model paths via --models (got {len(args.models)}).",
            file=sys.stderr,
        )
        return 1

    resolved_models: list[Path] = []
    for m in args.models:
        mp = m.resolve()
        if not mp.is_file():
            print(f"[ERROR] Candidate GGUF model file not found: {mp}", file=sys.stderr)
            return 1
        resolved_models.append(mp)

    results: list[ModelBenchmarkResult] = []
    for model_path in resolved_models:
        try:
            res = benchmark_model(
                server_bin=server_bin,
                model_path=model_path,
                host=args.host,
                port=args.port,
                ctx_size=args.ctx_size,
                threads=args.threads,
            )
            results.append(res)
        except Exception as exc:
            print(f"[ERROR] Failed benchmarking {model_path.name}: {exc}", file=sys.stderr)
            return 1

    print_summary(avx2_ok, results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
