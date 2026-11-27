"""Rule-first intent matcher + grammar-constrained LLM tool registry enforcing allowlist, exact confirmation, 15s expiry, and speaker verification."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lax.automation.audit import AutomationAuditLogger
from lax.automation.tools import (
    mute_windows_volume,
    open_allowlisted_application,
    open_allowlisted_website,
    perform_desktop_action,
    run_allowlisted_script,
    search_local_files,
    set_windows_volume,
)
from lax.brain.llm_client import LlamaServerClient
from lax.core.config import LaxConfig

# Require an explicit volume-setting verb ("set", "turn", "change", "adjust") so "volume 2 of the book" never triggers
VOLUME_SET_RE = re.compile(
    r"\b(?:set|turn|change|adjust)\s+(?:the\s+|my\s+)?(?:system\s+|speaker\s+|windows\s+)?volume\s+(?:to\s+|down\s+to\s+|up\s+to\s+)?(\d{1,3})\s*%?\b",
    re.I,
)
VOLUME_MUTE_RE = re.compile(r"\b(mute|unmute)\s+(?:the\s+|my\s+)?(?:volume|audio|sound|speakers)\b", re.I)
OPEN_APP_RE = re.compile(r"\b(?:open|launch|start)\s+(notepad|calculator|explorer|task[ _]manager)\b", re.I)
OPEN_SITE_RE = re.compile(r"\b(?:open|go to|browse)\s+(github|python[ _]docs|local[ _]docs)\b", re.I)
RUN_SCRIPT_RE = re.compile(r"\b(?:run|execute)\s+(?:script\s+)?(check_hardware)\b", re.I)
SCREENSHOT_RE = re.compile(r"\b(?:take\s+a\s+screenshot|capture\s+screen)\b", re.I)

SEARCH_TRIGGER_RE = re.compile(r"\b(?:search|find|look\s+for)\b", re.I)
SEARCH_FILLER_WORDS = {
    "search",
    "find",
    "look",
    "looking",
    "for",
    "the",
    "my",
    "a",
    "an",
    "file",
    "files",
    "document",
    "documents",
    "named",
    "called",
    "in",
    "on",
    "computer",
    "folders",
    "please",
    "lax",
    "hey",
}

# Exact full-utterance confirmation and cancellation regexes (prevents "I'm not sure" or "okay never mind" from confirming!)
EXACT_CONFIRM_RE = re.compile(
    r"^\s*(?:yes|yes\s+please|yes\s+confirm|confirm|confirm\s+action|approve|do\s+it|go\s+ahead)\s*[.!]?\s*$",
    re.I,
)
EXACT_CANCEL_RE = re.compile(
    r"^\s*(?:no|no\s+thanks|no\s+cancel|cancel|stop|abort|never\s*mind|don't|do\s+not)\s*[.!]?\s*$",
    re.I,
)


def extract_file_search_query(user_text: str) -> str | None:
    """Extract the target filename from natural queries like 'search for the file budget' or 'search my files for invoice.pdf'."""
    lower = user_text.lower()
    if not ("file" in lower or "document" in lower) or not SEARCH_TRIGGER_RE.search(lower):
        return None
    tokens = re.findall(r"[a-zA-Z0-9_.\-]+", user_text)
    meaningful = [t.strip(".") for t in tokens if t.strip(".").lower() not in SEARCH_FILLER_WORDS and len(t.strip(".")) >= 2]
    if not meaningful:
        return None
    return meaningful[-1]


@dataclass
class AutomationProposal:
    """Represents a matched tool call ready for execution or user confirmation."""

    tool_name: str
    args: dict[str, Any]
    is_risky: bool
    summary_prompt: str
    created_at: float = field(default_factory=time.monotonic)


class ToolRegistry:
    """Matches automation intents via deterministic rules first, falls back to JSON-schema LLM, and enforces allowlist."""

    def __init__(self, config: LaxConfig, audit_logger: AutomationAuditLogger) -> None:
        self.config = config
        self.audit = audit_logger
        self.enabled: bool = bool(self.config.get("automation", "enabled", True))
        self.require_speaker: bool = bool(self.config.get("automation", "require_speaker_verification", True))
        self.require_confirm: bool = bool(self.config.get("automation", "require_confirmation_for_risky", True))
        self.confirmation_timeout_s: float = float(self.config.get("automation", "confirmation_timeout_s", 15.0))
        self.file_search_timeout_s: float = float(self.config.get("automation", "file_search_timeout_s", 2.0))
        self.file_search_max_files: int = int(self.config.get("automation", "file_search_max_files", 2500))

        self.allowlist_path: Path = self.config.resolve_path(
            self.config.get("automation", "allowlist_path", "lax/automation/allowlist.json")
        )
        self.allowlist: dict[str, Any] = self._load_allowlist()
        self._pending_proposal: AutomationProposal | None = None

    def _load_allowlist(self) -> dict[str, Any]:
        if not self.allowlist_path.is_file():
            return {}
        return json.loads(self.allowlist_path.read_text(encoding="utf-8"))

    def is_proposal_allowlisted(self, proposal: AutomationProposal) -> bool:
        """Return True if the proposed tool and target exist in allowlist.json (distinct from runtime execution success)."""
        t = proposal.tool_name
        a = proposal.args
        if t in ("set_volume", "mute_volume", "search_files"):
            return True
        if t == "open_app":
            return str(a.get("app", "")).lower() in self.allowlist.get("applications", {})
        if t == "open_website":
            return str(a.get("site", "")).lower() in self.allowlist.get("websites", {})
        if t == "run_script":
            return str(a.get("script", "")).lower() in self.allowlist.get("scripts", {})
        if t == "desktop_action":
            return str(a.get("action", "")) in self.allowlist.get("desktop_actions", [])
        return False

    @property
    def has_pending_confirmation(self) -> bool:
        """Return True if a risky action is awaiting confirmation and has not expired (15-second timeout)."""
        if self._pending_proposal is None:
            return False
        if (time.monotonic() - self._pending_proposal.created_at) > self.confirmation_timeout_s:
            expired = self._pending_proposal
            self._pending_proposal = None
            self.audit.record(
                expired.tool_name,
                expired.args,
                False,
                False,
                self.is_proposal_allowlisted(expired),
                "EXPIRED_15S_TIMEOUT",
            )
            return False
        return True

    def match_intent(self, user_text: str, llm_client: LlamaServerClient | None = None) -> AutomationProposal | None:
        """Match computer action intent with rules first; only use grammar-constrained LLM if rules notice an action cue."""
        if not self.enabled:
            return None

        cleaned = user_text.strip()

        # 1. Rule-first matching
        m_vol = VOLUME_SET_RE.search(cleaned)
        if m_vol:
            lvl = max(0, min(100, int(m_vol.group(1))))
            return AutomationProposal("set_volume", {"level": lvl}, False, f"Set volume to {lvl}%")

        m_mute = VOLUME_MUTE_RE.search(cleaned)
        if m_mute:
            is_mute = m_mute.group(1).lower() == "mute"
            return AutomationProposal(
                "mute_volume", {"mute": is_mute}, False, f"{'Mute' if is_mute else 'Unmute'} audio"
            )

        m_app = OPEN_APP_RE.search(cleaned)
        if m_app:
            app_key = m_app.group(1).lower().replace(" ", "_")
            app_cfg = self.allowlist.get("applications", {}).get(app_key, {})
            risky = bool(app_cfg.get("risky", False))
            return AutomationProposal("open_app", {"app": app_key}, risky, f"Open application '{app_key}'")

        m_site = OPEN_SITE_RE.search(cleaned)
        if m_site:
            site_key = m_site.group(1).lower().replace(" ", "_")
            site_cfg = self.allowlist.get("websites", {}).get(site_key, {})
            risky = bool(site_cfg.get("risky", False))
            return AutomationProposal("open_website", {"site": site_key}, risky, f"Open website '{site_key}'")

        m_script = RUN_SCRIPT_RE.search(cleaned)
        if m_script:
            s_key = m_script.group(1).lower()
            s_cfg = self.allowlist.get("scripts", {}).get(s_key, {})
            risky = bool(s_cfg.get("risky", True))
            return AutomationProposal("run_script", {"script": s_key}, risky, f"Run approved script '{s_key}'")

        if SCREENSHOT_RE.search(cleaned):
            return AutomationProposal(
                "desktop_action", {"action": "take_screenshot"}, False, "Take a desktop screenshot"
            )

        file_query = extract_file_search_query(cleaned)
        if file_query:
            return AutomationProposal(
                "search_files", {"query": file_query}, False, f"Search local files for '{file_query}'"
            )

        # 2. Grammar-constrained LLM fallback only when an explicit automation verb is present
        action_verbs = (
            "set volume",
            "change volume",
            "open ",
            "launch ",
            "search file",
            "find file",
            "run script",
            "screenshot",
            "minimize",
        )
        if llm_client is not None and any(v in cleaned.lower() for v in action_verbs) and llm_client.is_healthy():
            sys_prompt = (
                "Map the user request to an approved tool JSON object: "
                "tools are 'set_volume' ({level:int}), 'mute_volume' ({mute:bool}), "
                "'open_app' ({app:str}), 'open_website' ({site:str}), 'search_files' ({query:str}), "
                "'run_script' ({script:str}), 'desktop_action' ({action:str})."
            )
            structured = llm_client.generate_structured_tool_call(sys_prompt, cleaned)
            if structured:
                t_name = str(structured.get("tool", ""))
                t_args = dict(structured.get("args", {}))
                is_risky = t_name in ("run_script", "desktop_action") or t_args.get("app") == "task_manager"
                return AutomationProposal(t_name, t_args, is_risky, f"Execute {t_name} with {t_args}")

        return None

    def stage_or_execute(self, proposal: AutomationProposal, speaker_verified: bool) -> tuple[bool, str]:
        """Enforce speaker verification and risky-action confirmation before running any tool."""
        allowlisted = self.is_proposal_allowlisted(proposal)
        if self.require_speaker and not speaker_verified:
            self.audit.record(proposal.tool_name, proposal.args, False, False, allowlisted, "DENIED_SPEAKER_UNVERIFIED")
            return False, "I can only perform computer actions when I verify your voice."

        if not allowlisted:
            self.audit.record(proposal.tool_name, proposal.args, speaker_verified, False, False, "DENIED_NOT_IN_ALLOWLIST")
            return False, f"Sorry, '{proposal.tool_name}' with those parameters is not in my allowlist."

        if self.require_confirm and proposal.is_risky:
            self._pending_proposal = proposal
            return (
                False,
                f"Just to be safe—do you want me to {proposal.summary_prompt}? Say 'yes confirm' within {int(self.confirmation_timeout_s)} seconds or click Confirm on screen.",
            )

        return self._execute_now(proposal, speaker_verified=speaker_verified, user_confirmed=True)

    def handle_confirmation_reply(self, reply_text: str, speaker_verified: bool) -> tuple[bool, str] | None:
        """Process exact spoken or GUI confirmation within 15 seconds while re-checking speaker verification."""
        if not self.has_pending_confirmation or self._pending_proposal is None:
            return None

        proposal = self._pending_proposal
        allowlisted = self.is_proposal_allowlisted(proposal)
        cleaned = reply_text.strip()

        if EXACT_CONFIRM_RE.match(cleaned):
            self._pending_proposal = None
            if self.require_speaker and not speaker_verified:
                self.audit.record(
                    proposal.tool_name,
                    proposal.args,
                    False,
                    True,
                    allowlisted,
                    "DENIED_CONFIRMATION_SPEAKER_UNVERIFIED",
                )
                return False, "I couldn't verify your voice on the confirmation, so I cancelled that action."
            return self._execute_now(proposal, speaker_verified=speaker_verified, user_confirmed=True)

        if EXACT_CANCEL_RE.match(cleaned):
            self._pending_proposal = None
            self.audit.record(proposal.tool_name, proposal.args, speaker_verified, False, allowlisted, "CANCELLED_BY_OWNER")
            return False, "Okay, I cancelled that action."

        # Any other phrase (e.g. "I'm not sure", "okay never mind") cancels the pending risky proposal safely
        self._pending_proposal = None
        self.audit.record(
            proposal.tool_name,
            proposal.args,
            speaker_verified,
            False,
            allowlisted,
            f"CANCELLED_AMBIGUOUS_REPLY:{cleaned[:40]}",
        )
        return False, "Since that wasn't an exact confirmation, I cancelled the pending action to stay safe."

    def _execute_now(
        self,
        proposal: AutomationProposal,
        speaker_verified: bool,
        user_confirmed: bool,
    ) -> tuple[bool, str]:
        """Execute an allowlisted tool and write an audit log entry recording allowlist status and execution outcome."""
        t = proposal.tool_name
        a = proposal.args
        allowlisted = self.is_proposal_allowlisted(proposal)
        ok = False
        msg = "That action is not on my allowlist."

        if t == "set_volume":
            ok, msg = set_windows_volume(int(a.get("level", 50)))
        elif t == "mute_volume":
            ok, msg = mute_windows_volume(bool(a.get("mute", True)))
        elif t == "open_app":
            ok, msg = open_allowlisted_application(str(a.get("app", "")), self.allowlist)
        elif t == "open_website":
            ok, msg = open_allowlisted_website(str(a.get("site", "")), self.allowlist)
        elif t == "search_files":
            ok, msg = search_local_files(
                str(a.get("query", "")),
                self.allowlist,
                timeout_s=self.file_search_timeout_s,
                max_visited_files=self.file_search_max_files,
            )
        elif t == "run_script":
            ok, msg = run_allowlisted_script(str(a.get("script", "")), self.allowlist, self.config.project_root)
        elif t == "desktop_action":
            save_dir = self.config.resolve_path("data/screenshots")
            ok, msg = perform_desktop_action(str(a.get("action", "")), self.allowlist, save_dir)

        outcome_tag = f"{'EXECUTED_OK' if ok else 'EXECUTION_FAILED'}:{msg}"
        self.audit.record(
            tool_name=t,
            args=a,
            speaker_verified=speaker_verified,
            confirmed=user_confirmed,
            allowed=allowlisted,
            outcome=outcome_tag,
        )
        return ok, msg
