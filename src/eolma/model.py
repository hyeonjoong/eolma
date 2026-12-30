"""Estimate from past requests, and check the estimates against what really happened.

Everything here works on logarithms, because times and token counts differ by factors and not by fixed amounts.

The check never looks ahead. A request is estimated only from requests that had ended before it was sent, and its
range is widened or narrowed only by the misses on such requests. This is split conformal prediction for quantiles
(CQR), with the split made by time instead of at random.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left, insort
from heapq import heappop, heappush

from .features import likeness

TARGETS = {
    "seconds": lambda r: r["seconds"],
    "output": lambda r: r["tokens"]["output"],
    "tokens": lambda r: sum(r["tokens"].values()),
}
METHODS = ("similar", "project", "overall")
SIMILAR, MIN_PAST, MIN_PROJECT, MIN_MISSES, MIN_SCORED = 25, 20, 5, 20, 50
OUTSIDE = 0.1  # share allowed below and above the range, so the range should hold 80%


def usable(records: list[dict]) -> list[dict]:
    """Requests that ran to their end. A stopped one shows how long it ran, not how long it would have taken."""
    return [r for r in records if r["finished"] and r["seconds"] > 0]


def prepare(records: list[dict]) -> list[dict]:
    for r in records:
        r["f"]["_set"] = set(r["f"]["words"])
        r["_y"] = {t: math.log(max(1, get(r))) for t, get in TARGETS.items()}
    return records


def last_model(records: list[dict], project: str) -> str:
    """The model a new prompt will probably run on: the last one used in the project, or anywhere."""
    used = (r["model"] for r in reversed(records) if r["model"] and r["project"] == project)
    return next(used, None) or next((r["model"] for r in reversed(records) if r["model"]), "")


def closeness(new: dict, old: dict) -> float:
    """Wording and length first, then the same project, a similar place in the session, the same model."""
    place = min(new["nth"], old["nth"]) / max(new["nth"], old["nth"])
    return 0.65 * likeness(new["f"], old["f"]) + 0.2 * (new["project"] == old["project"]) + 0.1 * place + 0.05 * (new["model"] == old["model"])


def nearest(new: dict, past: list[dict], k: int = SIMILAR) -> list[tuple[float, dict]]:
    return sorted(((closeness(new, r), r) for r in past), key=lambda p: -p[0])[:k]


def spread(values: list[float], weights: list[float] | None = None) -> tuple[float, float, float]:
    """10%, 50% and 90% points."""
    if weights is None:
        values, n = sorted(values), len(values)
        lo, mid, hi = (values[max(0, math.ceil(q * n - 1e-9) - 1)] for q in (OUTSIDE, 0.5, 1 - OUTSIDE))
        return lo, mid, hi
    pairs = sorted(zip(values, weights, strict=True))
    total, run, sums = sum(w for _, w in pairs), 0.0, []
    for _, w in pairs:
        run += w
        sums.append(run)
    lo, mid, hi = (pairs[min(len(pairs) - 1, bisect_left(sums, q * total - 1e-9))][0] for q in (OUTSIDE, 0.5, 1 - OUTSIDE))
    return lo, mid, hi


class Past:
    """The values of past requests, kept sorted, so that a check over a long history need not sort them again each time."""

    def __init__(self, records: list[dict] | tuple = ()) -> None:
        self.overall: dict[str, list[float]] = {t: [] for t in TARGETS}
        self.projects: dict[str, dict[str, list[float]]] = {}
        for r in records:
            self.add(r)

    def add(self, r: dict) -> None:
        mine = self.projects.setdefault(r["project"], {t: [] for t in TARGETS})
        for t, y in r["_y"].items():
            insort(self.overall[t], y)
            insort(mine[t], y)

    def project(self, name: str) -> dict[str, list[float]] | None:
        mine = self.projects.get(name)
        return mine if mine and len(mine["seconds"]) >= MIN_PROJECT else None


def raw(new: dict, past: list[dict], values: Past) -> tuple[dict, list]:
    """First guess of every method for every target, before the range is corrected."""
    near = nearest(new, past)
    mine = values.project(new["project"]) or values.overall
    out: dict = {m: {} for m in METHODS}
    for t in TARGETS:
        out["similar"][t] = spread([r["_y"][t] for _, r in near], [w for w, _ in near])
        out["project"][t] = spread(mine[t])
        out["overall"][t] = spread(values.overall[t])
    return out, near


def margin(misses: list[float]) -> float:
    """The conformal step: how far to move one end of the range so that about 90% of past misses fall inside."""
    n = len(misses)
    return sorted(misses)[min(n, math.ceil((n + 1) * (1 - OUTSIDE))) - 1]


def corrected(guess: tuple[float, float, float], shift: tuple[float, float]) -> tuple[float, float, float]:
    lo, mid, hi = guess
    return min(lo - shift[0], mid), mid, max(hi + shift[1], mid)


def replay(records: list[dict]) -> list[dict]:
    """Walk through history in the order requests were sent and estimate each one from what had ended by then."""
    records = sorted(records, key=lambda r: r["at"])
    out: list[dict] = []
    values, running, open_steps = Past(), [], []  # the last two: what has not ended yet, the earliest end first
    misses: dict = {m: {t: ([], []) for t in TARGETS} for m in METHODS}
    for i, new in enumerate(records):
        while running and running[0][0] < new["at"]:
            values.add(records[heappop(running)[1]])
        while open_steps and open_steps[0][0] < new["at"]:
            for m, of_method in out[heappop(open_steps)[1]]["miss"].items():
                for t, ends in of_method.items():
                    insort(misses[m][t][0], ends[0])
                    insort(misses[m][t][1], ends[1])
        heappush(running, (new["end"], i))
        past = [r for r in records[:i] if r["end"] < new["at"]]
        if len(past) < MIN_PAST:
            continue
        # The model that answered is known only afterwards, so the check guesses it the way a real estimate does.
        guess, _ = raw(new | {"model": last_model(past, new["project"])}, past, values)
        step = {"at": new["at"], "end": new["end"], "session": new["session"], "y": new["_y"], "miss": {}, "range": {}}
        for m in METHODS:
            step["miss"][m] = {t: (guess[m][t][0] - new["_y"][t], new["_y"][t] - guess[m][t][2]) for t in TARGETS}
            step["range"][m] = {t: corrected(guess[m][t], (margin(misses[m][t][0]), margin(misses[m][t][1]))) for t in TARGETS} if len(misses[m]["seconds"][0]) >= MIN_MISSES else None
        heappush(open_steps, (new["end"], len(out)))
        out.append(step)
    return out


def range_score(y: float, lo: float, hi: float) -> float:
    """Interval score: width plus a fine for missing. Lower is better, and neither huge nor tiny ranges win."""
    return hi - lo + (max(0.0, lo - y) + max(0.0, y - hi)) / OUTSIDE


def better(old: list[float], new: list[float], sessions: list[str], rounds: int = 1000) -> bool:
    """Is `new` lower than `old` in at least 95% of resamples? Whole sessions are drawn, as their requests are alike."""
    groups: dict[str, list[float]] = {}
    for a, b, s in zip(old, new, sessions, strict=True):
        groups.setdefault(s, []).append(a - b)
    sums = [sum(g) for g in groups.values()]
    dice = random.Random(0)
    return sum(sum(dice.choices(sums, k=len(sums))) > 0 for _ in range(rounds)) >= 0.95 * rounds


def evaluate(records: list[dict]) -> dict:
    """Scores of each method, which one to use for each target, and the misses that set its range."""
    steps = replay(records)
    scored = [s for s in steps if s["range"]["similar"]]
    out: dict = {"scored": len(scored), "sessions": len({s["session"] for s in scored}), "targets": {}}
    for t in TARGETS:
        table, off, score = {}, {}, {}
        for m in METHODS:
            got = [(s["y"][t], *s["range"][m][t]) for s in scored]
            off[m] = [abs(y - mid) for y, _, mid, _ in got]
            score[m] = [range_score(y, lo, hi) for y, lo, _, hi in got]
            if got:
                n = len(got)
                table[m] = {
                    "coverage": sum(lo - 1e-9 <= y <= hi + 1e-9 for y, lo, _, hi in got) / n,
                    "off_by": math.exp(sum(off[m]) / n),
                    "width": math.exp(sum(hi - lo for _, lo, _, hi in got) / n),
                    "score": sum(score[m]) / n,
                }
        use, beats = "overall", False
        if table:
            use = min(("overall", "project"), key=lambda m: table[m]["off_by"])
            who = [s["session"] for s in scored]
            beats = len(scored) >= MIN_SCORED and better(off[use], off["similar"], who) and table["similar"]["score"] <= table[use]["score"]
        base = use
        use = "similar" if beats else use
        shift = {m: [margin([s["miss"][m][t][end] for s in steps]) for end in (0, 1)] if len(steps) >= MIN_MISSES else None for m in METHODS}
        out["targets"][t] = {"use": use, "beats_baseline": beats, "baseline": base, "shift": shift, "methods": table}
    return out


def estimate(new: dict, past: list[dict], checked: dict) -> dict:
    """Median and 80% range for a new request, with the method that did best in the check."""
    values = Past(past)
    guess, near = raw(new, past, values)
    out: dict = {"targets": {}, "near": near}
    for t in TARGETS:
        c = checked["targets"][t]
        # Too few requests in this project for a median of its own: this is then the median of all requests, with its own range.
        use = "overall" if c["use"] == "project" and not values.project(new["project"]) else c["use"]
        lo, mid, hi = corrected(guess[use][t], c["shift"][use] or (0, 0))
        table = c["methods"].get(use)
        out["targets"][t] = {"median": math.exp(mid), "low": math.exp(lo), "high": math.exp(hi), "method": use, "held": table["coverage"] if table else None}
    return out
