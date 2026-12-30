"""Command line."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import __version__, hook
from .features import features
from .model import MIN_PAST, MIN_SCORED, SIMILAR, estimate, last_model, nearest, prepare, usable
from .store import EolmaError, load, update

COMMANDS = {"check", "log", "index", "connect", "disconnect", "hook"}
STALE = 3600
NAMES = {"seconds": "Time", "output": "Tokens written", "tokens": "Tokens in all"}
METHOD = {"similar": "similar requests", "project": "median of the project", "overall": "median of all requests"}


def span(seconds: float) -> str:
    if seconds < 59.5:
        return f"{max(1, round(seconds))} s"
    if seconds < 3570:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"


def count(n: float) -> str:
    for size, mark in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= size * 0.9995:
            v = n / size
            return f"{v:.1f}{mark}" if v < 9.95 else f"{v:.0f}{mark}"
    return str(round(n))


def show(target: str, value: float) -> str:
    return span(value) if target == "seconds" else count(value)


def describe(text: str, index: dict, project: str, model: str | None = None, session: str | None = None) -> dict:
    """The new prompt in the same form as a past record."""
    records = index["records"]
    model = model or last_model(records, project)
    nth = max((r["nth"] for r in records if r["session"] == session), default=0) + 1 if session else 1
    return {"project": project, "model": model, "nth": nth, "f": features(text, index["salt"])}


def guess(text: str, index: dict, project: str, model: str | None = None, session: str | None = None) -> dict:
    past = usable(index["records"])
    if len(past) < MIN_PAST:
        return {"enough": False, "finished_requests": len(past), "needed": MIN_PAST}
    new = describe(text, index, project, model, session)
    new["f"]["_set"] = set(new["f"]["words"])
    prepare(index["records"])
    e = estimate(new, past, index["check"])
    around = [r for _, r in nearest(new, index["records"])]
    similar = []
    for score, r in e["near"][:3]:
        a, b = new["f"], r["f"]
        shared = len(a["_set"] & b["_set"]) / math.sqrt(len(a["_set"]) * len(b["_set"])) if a["_set"] and b["_set"] else 0.0
        why = [f"wording {shared:.0%} alike"] if shared >= 0.05 else []
        why += ["similar length"] if 0.5 <= (a["chars"] + 20) / (b["chars"] + 20) <= 2 else []
        why += ["same project"] if r["project"] == project else []
        similar.append({"at": r["at"], "project": r["project"], "seconds": r["seconds"], "tokens": sum(r["tokens"].values()), "closeness": round(score, 3), "why": why, "text": r.get("text")})
    trouble = sum(r["interrupted"] or r["corrected"] for r in around)
    out = {"enough": True, "finished_requests": len(past), "scored": index["check"]["scored"], "model": new["model"], "project": project}
    return out | {"estimate": e["targets"], "similar": similar, "stopped_or_corrected": trouble, "looked_at": len(around)}


def day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def estimate_text(g: dict) -> str:
    if not g["enough"]:
        return f"Not enough history for an estimate: {g['finished_requests']} finished requests, {g['needed']} needed."
    out = []
    for t, name in NAMES.items():
        e = g["estimate"][t]
        out.append(f"{name:<15} about {show(t, e['median']):<8} 80% range {show(t, e['low'])} to {show(t, e['high'])}")
    use = {e["method"] for e in g["estimate"].values()}
    if g["scored"] < MIN_SCORED:
        how = " and ".join(sorted(METHOD[u] for u in use))
        out.append(f"\nToo early to tell whether similar requests predict better ({g['scored']} checked, {MIN_SCORED} needed), so this is the {how}.")
    elif use == {"similar"}:
        out.append(f"\nFrom the {min(SIMILAR, g['finished_requests'])} most similar of {g['finished_requests']} finished requests.")
    elif "similar" in use:
        from_base = ", ".join(NAMES[t].lower() for t, e in g["estimate"].items() if e["method"] != "similar")
        out.append(f"\nFrom similar requests, except {from_base}: there, similar requests did not beat a plain median, so the plain median is shown.")
    else:
        how = " and ".join(sorted(METHOD[u] for u in use))
        out.append(f"\nSimilar requests did not predict better than a plain median in your history, so this is the {how}, whatever the prompt says.")
    held = g["estimate"]["seconds"]["held"]
    if held is None:
        out.append("The range has not been checked yet: more history is needed.")
    else:
        out.append(f"On {g['scored']} past requests, time ranges made this way held the real time in {held:.0%}.")
    out.append("\nClosest past requests:")
    for s in g["similar"]:
        out.append(f"  {day(s['at'])}  {span(s['seconds']):>7}  {count(s['tokens']):>6} tokens  {s['project']}  ({', '.join(s['why']) or 'little in common'})")
        if s["text"]:
            out.append(f"              {s['text']}")
    if g["stopped_or_corrected"]:
        out.append(f"Of the {g['looked_at']} most similar, {g['stopped_or_corrected']} were stopped or corrected by you.")
    return "\n".join(out)


def check_text(index: dict) -> str:
    c, records = index["check"], index["records"]
    done = len(usable(records))
    out = [f"{len(records)} requests in {index['files']} files, {done} ran to their end."]
    if index["unread"]:
        out.append(f"{index['unread']} files could not be read.")
    if not c["scored"]:
        return "\n".join([*out, "Not enough history to check the estimates. About 45 finished requests are needed."])
    out.append(f"Each of the last {c['scored']} (from {c['sessions']} sessions) was estimated only from requests that had ended before it was sent.")
    for t, name in NAMES.items():
        r = c["targets"][t]
        out.append(f"\n{name}")
        out.append(f"  {'method':<24}{'typically off by':>17}{'80% range held':>16}{'range spans':>13}{'range score':>13}")
        for m, v in r["methods"].items():
            out.append(f"  {METHOD[m]:<24}{'x' + format(v['off_by'], '.2f'):>17}{format(v['coverage'], '.0%'):>16}{'x' + format(v['width'], '.0f'):>13}{v['score']:>13.2f}")
        if r["beats_baseline"]:
            out.append(f"  Similar requests beat the {METHOD[r['baseline']]}. They are used.")
        elif c["scored"] < MIN_SCORED:
            out.append(f"  Too few to tell ({MIN_SCORED} needed). The {METHOD[r['baseline']]} is used.")
        else:
            out.append(f"  Similar requests do not clearly beat the {METHOD[r['baseline']]}. The {METHOD[r['baseline']]} is used.")
    out.append("\nOff by x2 means half or double. Range score: width plus a fine for each miss, lower is better.")
    return "\n".join(out)


def log_rows(index: dict, limit: int) -> list[dict]:
    keep = ("at", "project", "model", "seconds", "tokens", "tools", "turns", "agents", "finished", "interrupted", "corrected", "text")
    return [{k: r[k] for k in keep if k in r} for r in index["records"][-limit:]] if limit > 0 else []


def log_text(rows: list[dict]) -> str:
    if not rows:
        return "No requests found."
    out = [f"{'sent':<17}{'time':>8}{'written':>9}{'in all':>8}{'tools':>7}{'agents':>8}  project"]
    for r in rows:
        note = "stopped" if r["interrupted"] else "" if r["finished"] else "not finished"
        note = ", ".join(x for x in (note, "corrected" if r["corrected"] else "") if x)
        sent = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["at"]))
        used = f"{span(r['seconds']):>8}{count(r['tokens']['output']):>9}{count(sum(r['tokens'].values())):>8}{r['tools']:>7}{r['agents']:>8}"
        out.append(f"{sent:<17}{used}  {r['project']}" + (f"  ({note})" if note else ""))
        if r.get("text"):
            out.append(f"{'':<17}{r['text']}")
    return "\n".join(out)


def fresh(max_age: float = STALE) -> dict:
    index = load()
    if index and 0 <= time.time() - index["made"] < max_age:
        return index
    if not index:
        print("Reading past sessions for the first time. This can take a while.", file=sys.stderr)
    return update()


def parser(command: str | None) -> argparse.ArgumentParser:
    if command is None:
        p = argparse.ArgumentParser(
            prog="eolma",
            description="How long a request will probably take and how many tokens it will use, from your own past Claude Code sessions.",
            epilog="Commands: eolma check (how good the estimates are on your data), eolma log (past requests), eolma index (read sessions again), "
            "eolma connect (show an estimate with every prompt), eolma disconnect (stop that).",
        )
        p.add_argument("prompt", nargs="+", help="the request you are about to make, or - to read it from standard input")
        p.add_argument("--project", help="project folder name (default: this folder)")
        p.add_argument("--model", help="model id (default: the last one used in the project)")
        p.add_argument("--version", action="version", version=__version__)
    else:
        p = argparse.ArgumentParser(prog=f"eolma {command}")
    if command == "log":
        p.add_argument("-n", type=int, default=20, help="how many requests (default 20)")
    if command == "index":
        p.add_argument("--from", dest="source", type=Path, metavar="FOLDER", help="folder with session files, also for later runs (at first: ~/.claude/projects)")
        p.add_argument("--keep-text", action=argparse.BooleanOptionalAction, help="also keep the first 100 characters of each prompt, to show them in lists")
        p.add_argument("--headless", action=argparse.BooleanOptionalAction, help="also count prompts sent by scripts with claude -p")
    if command in ("connect", "disconnect"):
        p.add_argument("--settings", type=Path, default=Path(".claude/settings.local.json"), help="settings file (default: this project's .claude/settings.local.json)")
    if command not in ("connect", "disconnect", "hook"):
        p.add_argument("--json", action="store_true", help="print JSON")
    return p


def run(argv: list[str]) -> str:
    command = argv[0] if argv and argv[0] in COMMANDS else None
    a = parser(command).parse_args(argv[1:] if command else argv)
    if command == "connect":
        added = hook.connect(a.settings)
        return f"Added to {a.settings}. New sessions show an estimate with every prompt." if added else f"{a.settings} already has it."
    if command == "disconnect":
        gone = hook.disconnect(a.settings)
        return f"Removed from {a.settings}. Sessions that are already open may show estimates until they end." if gone else f"There is no eolma hook in {a.settings}."
    if command == "index":
        index = update(a.source, a.keep_text, a.headless)
        done = len(usable(index["records"]))
        facts = {"files": index["files"], "unread": index["unread"], "requests": len(index["records"]), "finished": done, "keeps_text": index["options"]["keep_text"]}
        if a.json:
            return json.dumps(facts)
        text = "kept (first 100 characters)" if facts["keeps_text"] else "not kept"
        return f"{facts['requests']} requests from {facts['files']} files, {done} ran to their end. Prompt text is {text}."
    if command == "check":
        index = fresh()
        return json.dumps(index["check"], indent=2) if a.json else check_text(index)
    if command == "log":
        rows = log_rows(fresh(), a.n)
        return json.dumps(rows, ensure_ascii=False, indent=2) if a.json else log_text(rows)
    text = " ".join(a.prompt)
    if text == "-":
        text = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    if not text.strip():
        raise EolmaError("The prompt is empty.")
    g = guess(text, fresh(), a.project or Path.cwd().name, a.model)
    return json.dumps(g, ensure_ascii=False, indent=2) if a.json else estimate_text(g)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    if argv[:1] == ["hook"]:
        return hook.main()
    try:
        print(run(argv))
    except (EolmaError, OSError) as e:
        print(f"eolma: {e}", file=sys.stderr)
        return 1
    return 0
