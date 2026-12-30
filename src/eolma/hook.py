"""UserPromptSubmit hook for Claude Code: show an estimate and get out of the way.

The estimate goes into systemMessage, which the person sees and the model does not. The hook reads only the finished
index. New sessions are read by a separate process that the hook starts and does not wait for.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .store import EolmaError, home, load
from .transcripts import NOT_TYPED

REFRESH = 600  # seconds between background updates


def refresh() -> None:
    """Start `eolma index` in the background, unless one was started a short time ago."""
    mark = home() / "refresh"
    try:
        if time.time() - mark.stat().st_mtime < REFRESH:
            return
    except OSError:
        pass
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        quiet["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        quiet["start_new_session"] = True
    # -P: without it, -m would import a json.py or secrets.py that lies in the project folder.
    subprocess.Popen([sys.executable, "-P", "-m", "eolma", "index"], **quiet)


def answer(d: dict) -> str:
    from .cli import guess, show

    text = str(d.get("prompt") or "")
    if not text.strip() or NOT_TYPED.match(text):
        return ""
    index = load()
    if not index:
        return "eolma: reading past sessions in the background. Estimates start with a later prompt."
    project = Path(str(d.get("cwd") or ".").replace("\\", "/")).name or "unknown"
    g = guess(text, index, project, session=str(d.get("session_id") or ""))
    if not g["enough"]:
        return ""
    s, n = g["estimate"]["seconds"], g["estimate"]["tokens"]
    line = f"eolma: about {show('seconds', s['median'])} (80% range {show('seconds', s['low'])} to {show('seconds', s['high'])}), "
    line += f"{show('tokens', n['median'])} tokens ({show('tokens', n['low'])} to {show('tokens', n['high'])})"
    return line + ("" if s["method"] == "similar" else ". Plain median, not specific to this prompt")


def main() -> int:
    """Never blocks a prompt: a failure is reported on stderr with exit code 1, which Claude Code lets pass."""
    try:
        d = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        text = answer(d if isinstance(d, dict) else {})
        if text:
            sys.stdout.buffer.write((json.dumps({"systemMessage": text}, ensure_ascii=False) + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
        refresh()
    except Exception as e:
        print(f"eolma hook failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


def connect(file: Path) -> bool:
    """Add the hook to a settings file. Returns False when it was already there. Keeps a copy of the old file."""
    found = shutil.which("eolma")
    command = f'"{found}" hook' if found else f'"{sys.executable}" -P -m eolma hook'
    try:
        old = file.read_text(encoding="utf-8") if file.exists() else ""
        data = json.loads(old) if old.strip() else {}
        have = data.setdefault("hooks", {}).setdefault("UserPromptSubmit", [])
        if not isinstance(have, list):
            raise ValueError("hooks.UserPromptSubmit is not a list")
    except (ValueError, AttributeError, TypeError) as e:
        raise EolmaError(f"{file} was not changed because it cannot be read: {e}") from e
    if re.search(r'\beolma(\.exe)?(\\")? hook"', json.dumps(have), re.I):
        return False
    have.append({"hooks": [{"type": "command", "command": command, "timeout": 5}]})
    file.parent.mkdir(parents=True, exist_ok=True)
    if old:
        shutil.copy2(file, file.with_name(file.name + ".before-eolma"))  # with its permissions, as settings can hold keys
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True
