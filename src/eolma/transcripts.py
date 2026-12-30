"""Read Claude Code session files and turn every request into one record.

What the files look like, checked on real ones:
- One model answer is written as several lines, one per block. Each line repeats the same message id and the same
  usage, so usage is counted once per id.
- Resuming or forking a session copies old lines into a new file with the same uuid, so a request is known by the
  uuid of its prompt.
- Subagents write to their own files below the session folder. Their promptId names the turn that started them.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .features import features

KINDS = {"input": "input_tokens", "output": "output_tokens", "cache_write": "cache_creation_input_tokens", "cache_read": "cache_read_input_tokens"}
ASKS = {"AskUserQuestion", "ExitPlanMode"}  # tools that wait for the person
# By default a shell command may run for 10 minutes at most. A longer silence is a permission question nobody answered, a closed
# laptop or a stopped app, unless a subagent was busy at the time, and its own file shows that.
SILENCE = 900
NOT_TYPED = re.compile(r"\s*<(?:local-command|bash-|task-notification|system-reminder|scheduled-task)")
CORRECTION = re.compile(
    r"\s*(?:no\b|nope|wrong|that'?s (?:not|wrong)|not what|undo|revert|stop\b|you (?:missed|forgot|broke)|still (?:not|broken|fail)|try again|redo"
    r"|아니(?!면)|틀렸|틀린|잘못|다시|되돌려|그게 아니|안\s?(?:돼|되|됨)|왜 (?:안|이렇게|또)|빠졌|빠뜨)",
    re.I,
)


def when(d: dict) -> float | None:
    try:
        return datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")).timestamp()
    except (KeyError, ValueError, AttributeError):
        return None


def rows(file: Path):
    with file.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and d.get("type") in ("user", "assistant") and isinstance(d.get("message"), dict):
                yield d


def blocks(d: dict) -> list[dict]:
    c = d["message"].get("content")
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return [x for x in c if isinstance(x, dict)] if isinstance(c, list) else []


class Work:
    """Time, tokens and tool calls of one request, or of one subagent."""

    def __init__(self) -> None:
        self.spans: list[list[float]] = []
        self.usage: dict[str, dict] = {}
        self.tools: set[str] = set()
        self.waiting: dict[str, float] = {}
        self.waits: list[list[float]] = []
        self.stop: str | None = None
        self.model = ""

    def begin(self, t: float) -> None:
        self.spans.append([t, t])

    def seen(self, t: float) -> None:
        if not self.spans:
            self.begin(t)
        if t - self.spans[-1][1] > SILENCE:
            self.begin(t)
        self.spans[-1][1] = max(self.spans[-1][1], t)

    def answer(self, d: dict, t: float | None) -> None:
        m = d["message"]
        model = m.get("model") or ""
        if model.startswith("<"):  # written by Claude Code itself, for example after an API error
            self.stop = "error"
            return
        self.model = self.model or model
        self.usage[m.get("id") or d.get("uuid") or str(len(self.usage))] = m.get("usage") or {}
        self.stop = m.get("stop_reason") or self.stop
        for b in blocks(d):
            if b.get("type") == "tool_use" and b.get("id"):
                self.tools.add(b["id"])
                if b.get("name") in ASKS and t is not None:
                    self.waiting[b["id"]] = t
        if t is not None:
            self.seen(t)

    def result(self, d: dict, t: float | None) -> None:
        if t is None:
            return
        for b in blocks(d):
            asked = self.waiting.pop(b.get("tool_use_id", ""), None)
            if asked is not None:
                self.waits.append([asked, t])
        self.seen(t)

    def tokens(self) -> dict[str, int]:
        return {k: sum(int(u.get(name) or 0) for u in self.usage.values()) for k, name in KINDS.items()}

    def busy(self) -> list[list[float]]:
        """Working time as separate stretches, with the waits for an answer cut out."""
        out = merge(self.spans)
        for a, b in merge(self.waits):
            out = [p for s, e in out for p in ([s, min(e, a)], [max(s, b), e]) if p[1] > p[0]]
        return out


def merge(spans: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def as_typed(text: str) -> str:
    """A slash command is stored in tags. Give it back as the person typed it, which is also how a new prompt arrives."""
    if not text.lstrip().startswith(("<command-name>", "<command-message>")):
        return text
    name, args = (text.partition(f"<command-{tag}>")[2].partition(f"</command-{tag}>")[0].strip() for tag in ("name", "args"))
    return f"{name} {args}".strip() or text


def is_result(d: dict) -> bool:
    return any(b.get("type") == "tool_result" for b in blocks(d))


def read_session(file: Path, salt: str, keep_text: bool = False, headless: bool = False) -> list[dict]:
    """One record per request a person made in this session file."""
    out: list[dict] = []
    work: Work | None = None
    last = 0.0
    for d in rows(file):
        if d.get("isSidechain"):
            continue
        t = when(d)
        if d["type"] == "assistant":
            if work:
                work.answer(d, t)
        elif is_result(d):
            if work:
                work.result(d, t)
                out[-1]["prompt_ids"].add(d.get("promptId"))
        elif not d.get("isMeta") and not d.get("isCompactSummary") and t is not None:
            text = as_typed("\n".join(b.get("text") or "" for b in blocks(d) if b.get("type") == "text"))
            origin = d.get("origin")
            kind = origin.get("kind") if isinstance(origin, dict) else None
            if text.startswith("[Request interrupted"):
                if out:
                    out[-1]["interrupted"] = True
            elif kind not in (None, "human") or NOT_TYPED.match(text):
                if work and "<local-command" not in text[:40]:  # a background job reported back: the same request goes on
                    work.begin(max(t, last))
                    out[-1]["prompt_ids"].add(d.get("promptId"))
            elif d.get("entrypoint") == "sdk-cli" and not headless:
                work = None  # a script ran claude -p, nobody typed this
            else:
                if out and CORRECTION.match(text):
                    out[-1]["corrected"] = True
                work = Work()
                work.begin(max(t, last))
                rec = {"id": d.get("uuid") or f"{file.stem}-{len(out)}", "at": work.spans[0][0], "project": Path((d.get("cwd") or "").replace("\\", "/")).name or "unknown"}
                rec |= {"session": file.stem, "nth": len(out) + 1, "interrupted": False, "corrected": False, "prompt_ids": {d.get("promptId")}, "work": work, "f": features(text, salt)}
                if keep_text:
                    rec["text"] = " ".join(text.split())[:100]
                out.append(rec)
        if t is not None:
            last = max(last, t)
    return [close(r) for r in out if r["work"].usage]


def close(r: dict) -> dict:
    w = r.pop("work")
    r["prompt_ids"] = sorted(p for p in r["prompt_ids"] if p)
    r |= {"model": w.model, "busy": w.busy(), "tokens": w.tokens(), "tools": len(w.tools), "turns": len(w.usage), "agents": 0}
    r["finished"] = w.stop in ("end_turn", "stop_sequence") and not r["interrupted"]
    return r


def read_subagent(file: Path) -> dict | None:
    """What one subagent used, and which turn started it."""
    work, prompt_id, name = Work(), None, file.stem
    for d in rows(file):
        t = when(d)
        prompt_id = prompt_id or d.get("promptId")
        name = d.get("agentId") or name
        if d["type"] == "assistant":
            work.answer(d, t)
        elif is_result(d):
            work.result(d, t)
        elif t is not None:
            work.begin(t)
    if not work.usage or not prompt_id:
        return None
    return {"agent": name, "prompt_id": prompt_id, "busy": work.busy(), "tokens": work.tokens(), "tools": len(work.tools), "turns": len(work.usage)}


def combine(sessions: list[dict], agents: list[dict]) -> list[dict]:
    """Drop copies of the same request, then add each subagent to the request that started it, once."""
    best: dict[str, dict] = {}
    for r in sessions:
        old = best.get(r["id"])
        if old is None or (r["turns"], r["finished"]) > (old["turns"], old["finished"]):
            best[r["id"]] = r | {"corrected": r["corrected"] or bool(old and old["corrected"])}
    owner = {p: r for r in best.values() for p in r["prompt_ids"]}
    unique = {}
    for a in agents:
        if a["agent"] not in unique or a["turns"] > unique[a["agent"]]["turns"]:
            unique[a["agent"]] = a
    extra: dict[str, list[dict]] = {}
    for a in unique.values():
        if a["prompt_id"] in owner:
            extra.setdefault(owner[a["prompt_id"]]["id"], []).append(a)
    out = []
    for r in best.values():
        mine = extra.get(r["id"], [])
        busy = merge(r["busy"] + [s for a in mine for s in a["busy"]])
        rec = {k: v for k, v in r.items() if k not in ("busy", "prompt_ids")}
        rec["tokens"] = {k: r["tokens"][k] + sum(a["tokens"][k] for a in mine) for k in KINDS}
        rec["tools"] += sum(a["tools"] for a in mine)
        rec["turns"] += sum(a["turns"] for a in mine)
        rec["agents"] = len(mine)
        rec["seconds"] = round(sum(e - s for s, e in busy), 1)
        rec["end"] = max([e for _, e in busy], default=r["at"])
        out.append(rec)
    return sorted(out, key=lambda r: r["at"])
