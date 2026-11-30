"""Approved Windows automation tools using pycaw, os.startfile, subprocess, webbrowser, pathlib, and pyautogui (last resort)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any


def _get_pycaw_volume_interface() -> Any:
    """Initialize COM on the calling worker thread and acquire pycaw IAudioEndpointVolume."""
    try:
        import comtypes  # type: ignore[import-not-found]

        comtypes.CoInitialize()
    except Exception:
        pass

    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore[import-not-found]

    devices = AudioUtilities.GetSpeakers()
    if hasattr(devices, "EndpointVolume") and devices.EndpointVolume is not None:
        return devices.EndpointVolume

    from comtypes import CLSCTX_ALL  # type: ignore[import-not-found]

    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return interface.QueryInterface(IAudioEndpointVolume)


def set_windows_volume(level_percent: int) -> tuple[bool, str]:
    """Set master speaker volume on Windows (0 to 100%) using pycaw."""
    clamped = max(0, min(100, int(level_percent)))
    try:
        volume = _get_pycaw_volume_interface()
        scalar = clamped / 100.0
        volume.SetMasterVolumeLevelScalar(scalar, None)
        return True, f"I set your Windows volume to {clamped} percent."
    except Exception as exc:
        return False, f"I couldn't adjust the Windows volume right now ({exc})."


def adjust_windows_volume(delta_percent: int) -> tuple[bool, str]:
    """Increase or decrease Windows master volume by a percentage-point delta."""
    try:
        volume = _get_pycaw_volume_interface()
        current = int(round(float(volume.GetMasterVolumeLevelScalar()) * 100))
        updated = max(0, min(100, current + int(delta_percent)))
        volume.SetMasterVolumeLevelScalar(updated / 100.0, None)
        direction = "increased" if updated >= current else "decreased"
        return True, f"I {direction} your Windows volume to {updated} percent."
    except Exception as exc:
        return False, f"I couldn't adjust the Windows volume right now ({exc})."


def mute_windows_volume(mute: bool = True) -> tuple[bool, str]:
    """Mute or unmute Windows master audio using pycaw."""
    try:
        volume = _get_pycaw_volume_interface()
        volume.SetMute(1 if mute else 0, None)
        state_word = "muted" if mute else "unmuted"
        return True, f"Okay, I {state_word} your system audio."
    except Exception as exc:
        return False, f"I couldn't change the mute state via pycaw ({exc})."


def open_allowlisted_application(app_key: str, allowlist: dict[str, Any]) -> tuple[bool, str]:
    """Open an application strictly from allowlist.json using os.startfile on Windows."""
    apps = allowlist.get("applications", {})
    entry = apps.get(app_key.lower())
    if not entry:
        return False, f"Sorry, '{app_key}' isn't in my approved application allowlist."

    target: str = str(entry["target"])
    try:
        if sys.platform == "win32" and hasattr(os, "startfile"):
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen([target])
        return True, f"Opening {entry.get('description', app_key)} for you now!"
    except Exception as exc:
        return False, f"I tried to open {app_key}, but Windows returned an error: {exc}"


def open_allowlisted_website(site_key: str, allowlist: dict[str, Any]) -> tuple[bool, str]:
    """Open an approved website URL from allowlist.json using webbrowser."""
    sites = allowlist.get("websites", {})
    entry = sites.get(site_key.lower())
    if not entry:
        return False, f"That site ('{site_key}') isn't in my approved website allowlist."

    url: str = str(entry["url"])
    try:
        webbrowser.open(url, new=2)
        return True, f"I opened {entry.get('description', site_key)} in your browser."
    except Exception as exc:
        return False, f"I couldn't open the browser for {site_key}: {exc}"


def _resolve_search_directories(roots: list[str]) -> list[Path]:
    """Resolve user folders including Windows OneDrive-redirected Documents/Desktop directories."""
    home = Path.home()
    candidate_bases: list[Path] = [home]
    for env_key in ("OneDriveConsumer", "OneDrive", "OneDriveCommercial"):
        env_val = os.environ.get(env_key)
        if env_val:
            od_path = Path(env_val)
            if od_path.is_dir() and od_path not in candidate_bases:
                candidate_bases.append(od_path)

    resolved: list[Path] = []
    seen: set[Path] = set()
    for base in candidate_bases:
        for folder_name in roots:
            target = (base / folder_name).resolve()
            if target.is_dir() and target not in seen:
                seen.add(target)
                resolved.append(target)
    return resolved


def search_local_files(
    query: str,
    allowlist: dict[str, Any],
    max_results: int = 5,
    timeout_s: float = 2.0,
    max_visited_files: int = 2500,
) -> tuple[bool, str]:
    """Search local files inside allowlisted user folders (including OneDrive redirection) with a strict deadline."""
    cleaned_q = query.strip().lower()
    if not cleaned_q:
        return False, "Tell me the name of the file you want me to search for."

    roots: list[str] = allowlist.get("search_roots", ["Documents", "Desktop", "Downloads"])
    search_dirs = _resolve_search_directories(roots)
    matches: list[Path] = []
    deadline: float = time.monotonic() + float(timeout_s)
    visited_files: int = 0
    limit_reached: bool = False
    skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", "AppData"}

    for root_dir in search_dirs:
        try:
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
                if time.monotonic() >= deadline or visited_files >= max_visited_files:
                    limit_reached = True
                    break
                for fname in filenames:
                    visited_files += 1
                    if cleaned_q in fname.lower():
                        matches.append(Path(dirpath) / fname)
                        if len(matches) >= max_results:
                            break
                    if visited_files >= max_visited_files or time.monotonic() >= deadline:
                        limit_reached = True
                        break
                if len(matches) >= max_results or limit_reached:
                    break
        except PermissionError:
            continue
        if len(matches) >= max_results or limit_reached:
            break

    if not matches:
        if limit_reached:
            return (
                True,
                f"I searched the first {visited_files:,} files before hitting the time/file safety limit and didn't find '{query}' yet.",
            )
        return True, f"I searched your allowed folders, but I didn't find any file matching '{query}'."

    formatted = ", ".join(m.name for m in matches)
    return True, f"I found {len(matches)} matching file(s): {formatted}."


def run_allowlisted_script(script_key: str, allowlist: dict[str, Any], project_root: Path) -> tuple[bool, str]:
    """Run an approved Python script from allowlist.json using subprocess."""
    scripts = allowlist.get("scripts", {})
    entry = scripts.get(script_key.lower())
    if not entry:
        return False, f"The script '{script_key}' is not on my approved script allowlist."

    script_path = (project_root / str(entry["path"])).resolve()
    if not script_path.is_file():
        return False, f"Approved script file not found at {script_path}."

    extra_args: list[str] = [str(a) for a in entry.get("args", [])]
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path), *extra_args],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=20.0,
            check=False,
        )
        if proc.returncode == 0:
            return True, f"I ran the approved script '{script_key}' successfully."
        return False, f"The script '{script_key}' exited with code {proc.returncode}."
    except Exception as exc:
        return False, f"Failed running approved script '{script_key}': {exc}"


def perform_desktop_action(action_name: str, allowlist: dict[str, Any], save_dir: Path) -> tuple[bool, str]:
    """Perform basic desktop action; uses PyAutoGUI strictly as a last resort when no OS API suffices."""
    allowed_actions: list[str] = allowlist.get("desktop_actions", [])
    if action_name not in allowed_actions:
        return False, f"Desktop action '{action_name}' is not in my allowlist."

    try:
        import pyautogui  # type: ignore[import-not-found]

        pyautogui.FAILSAFE = True
        if action_name == "minimize_all_windows":
            pyautogui.hotkey("win", "d")
            return True, "I toggled your desktop view."
        if action_name == "take_screenshot":
            save_dir.mkdir(parents=True, exist_ok=True)
            out_file = save_dir / f"lax_screenshot_{int(time.time())}.png"
            img = pyautogui.screenshot()
            img.save(str(out_file))
            return True, f"I saved a screenshot to {out_file.name}."
    except Exception as exc:
        return False, f"I couldn't complete that desktop action ({exc})."

    return False, "Unknown desktop action."
