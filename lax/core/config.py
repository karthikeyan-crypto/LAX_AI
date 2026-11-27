"""Configuration loader and runtime RAM safety monitor using tomllib and psutil."""

from __future__ import annotations

import gc
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass(frozen=True)
class MemoryHealth:
    """Snapshot of LAX process tree and system memory health."""

    lax_rss_mb: float
    system_available_mb: float
    is_warning: bool
    is_critical: bool


class LaxConfig:
    """Thread-safe and process-safe configuration wrapper backed by config.toml."""

    def __init__(self, config_path: Path | str = Path("lax/config.toml")) -> None:
        self.config_path: Path = Path(config_path).resolve()
        self.project_root: Path = self.config_path.parent.parent
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        """Read and parse the TOML configuration file."""
        if not self.config_path.is_file():
            raise FileNotFoundError(f"LAX configuration file missing: {self.config_path}")
        with self.config_path.open("rb") as fp:
            return tomllib.load(fp)

    def reload(self) -> None:
        """Reload configuration from disk."""
        self._data = self._load()

    def section(self, name: str) -> dict[str, Any]:
        """Return a configuration section dictionary."""
        sec = self._data.get(name)
        if not isinstance(sec, dict):
            return {}
        return dict(sec)

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Return a specific setting value from a section."""
        return self._data.get(section, {}).get(key, default)

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        """Resolve a configured path relative to the workspace root using pathlib."""
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    def check_memory_health(self, root_pid: int | None = None) -> MemoryHealth:
        """Measure total LAX process tree RSS across all 4 processes + llama-server and system free RAM using psutil."""
        target_proc = psutil.Process(root_pid) if root_pid is not None else psutil.Process()
        try:
            parent = target_proc.parent()
            if root_pid is None and parent is not None and "python" in parent.name().lower():
                target_proc = parent
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        rss_bytes: int = 0
        seen_pids: set[int] = set()
        try:
            rss_bytes += target_proc.memory_info().rss
            seen_pids.add(target_proc.pid)
            for child in target_proc.children(recursive=True):
                if child.pid in seen_pids:
                    continue
                seen_pids.add(child.pid)
                try:
                    rss_bytes += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        rss_mb: float = rss_bytes / (1024 * 1024)
        vm = psutil.virtual_memory()
        avail_mb: float = vm.available / (1024 * 1024)

        warn_mb: float = float(self.get("app", "ram_warning_mb", 1280))
        limit_mb: float = float(self.get("app", "ram_limit_mb", 1480))
        warn_free_mb: float = float(self.get("app", "ram_warning_free_mb", 350))
        crit_free_mb: float = float(self.get("app", "ram_critical_free_mb", 200))

        is_warning: bool = rss_mb >= warn_mb or avail_mb < warn_free_mb
        is_critical: bool = rss_mb >= limit_mb or avail_mb < crit_free_mb

        if is_warning:
            gc.collect()

        return MemoryHealth(
            lax_rss_mb=round(rss_mb, 1),
            system_available_mb=round(avail_mb, 1),
            is_warning=is_warning,
            is_critical=is_critical,
        )
