"""The index: what was learned from the session files, kept in one private folder."""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

from . import __version__
from .model import evaluate, prepare, usable
from .transcripts import combine, read_session, read_subagent

FORMAT = 1


class EolmaError(Exception):
    """A problem to show as a plain message."""


def home() -> Path:
    return Path(os.environ.get("EOLMA_HOME") or Path.home() / ".eolma")


def transcripts() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"


def _load(name: str) -> dict:
    try:
        d = json.loads((home() / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) and d.get("format") == FORMAT else {}


def _save(name: str, data: dict) -> None:
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        folder.chmod(0o700)
    tmp = folder / f"{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", errors="replace")
    tmp.replace(folder / name)


def update(source: Path | None = None, keep_text: bool | None = None, headless: bool | None = None) -> dict:
    """Read new and changed session files, rebuild the index and check the estimates again."""
    old = _load("files.json")
    source = (source or Path(old.get("source") or transcripts())).absolute()  # later runs may start in another folder
    if not source.is_dir():
        raise EolmaError(f"No Claude Code sessions found: {source} does not exist. Use eolma index --from FOLDER if they are somewhere else.")
    opts = old.get("options", {})
    want = {"keep_text": opts.get("keep_text", False) if keep_text is None else keep_text, "headless": opts.get("headless", False) if headless is None else headless}
    salt = old.get("salt") or secrets.token_hex(16)
    same = opts == want and old.get("source") == str(source) and old.get("version") == __version__
    known = old.get("files", {}) if same else {}
    files, unread = {}, 0
    for f in sorted(source.glob("*/**/*.jsonl")):
        session = f.parent.parent == source
        if not session and not ("subagents" in f.parts and f.name.startswith("agent")):
            continue
        key = f.relative_to(source).as_posix()
        try:
            st = f.stat()
            mark = [st.st_size, st.st_mtime_ns]
            if key in known and known[key]["mark"] == mark:
                files[key] = known[key]
                continue
            found = read_session(f, salt, **want) if session else read_subagent(f)
        except (OSError, ValueError, TypeError, AttributeError):  # gone, locked, or not in the form we know
            unread += 1
            continue
        files[key] = {"mark": mark, "session": session, "found": found}
    records = combine([r for v in files.values() if v["session"] for r in v["found"]], [v["found"] for v in files.values() if not v["session"] and v["found"]])
    before = load()
    if all(v is known.get(k) for k, v in files.items()) and len(files) == len(known) and before:
        return before | {"made": _touch(before)}
    checked = evaluate(prepare(usable(records)))
    for r in records:
        r.pop("_y", None)
        r["f"].pop("_set", None)
    files_now = {"format": FORMAT, "version": __version__, "salt": salt, "source": str(source), "options": want, "files": files}
    index = {"format": FORMAT, "version": __version__, "made": time.time(), "salt": salt, "options": want, "files": len(files), "unread": unread, "records": records, "check": checked}
    _save("index.json", index)
    _save("files.json", files_now)  # last: if we are stopped before this, the next update does the work again
    return index


def _touch(index: dict) -> float:
    """Nothing new was found: only note when we looked."""
    index["made"] = time.time()
    _save("index.json", index)
    return index["made"]


def load() -> dict:
    """The finished index, or nothing if another version of eolma made it."""
    index = _load("index.json")
    return index if index.get("version") == __version__ else {}
