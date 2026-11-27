"""Append-only JSONL audit logger for all LAX computer automation requests and executions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from lax.core.config import LaxConfig


class AutomationAuditLogger:
    """Records every automation tool match, allowlist decision, speaker verification state, and execution result."""

    def __init__(self, config: LaxConfig) -> None:
        self.config = config
        self.audit_path: Path = self.config.resolve_path(
            self.config.get("automation", "audit_log_path", "data/logs/automation_audit.jsonl")
        )
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        tool_name: str,
        args: dict[str, Any],
        speaker_verified: bool,
        confirmed: bool,
        allowed: bool,
        outcome: str,
    ) -> None:
        """Append a structured audit event line to data/logs/automation_audit.jsonl."""
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tool": tool_name,
            "args": args,
            "speaker_verified": speaker_verified,
            "user_confirmed": confirmed,
            "allowlisted": allowed,
            "outcome": outcome,
        }
        with self.audit_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
