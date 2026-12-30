"""Write an invented Claude Code history, to try eolma without your own sessions.

    python examples/make_history.py demo/projects
    EOLMA_HOME=demo/index eolma index --from demo/projects
    EOLMA_HOME=demo/index eolma check

Two kinds of request are mixed. "Explain" takes about 30 seconds, "refactor" about 10 minutes, each give or take a
random factor. With --no-pattern the time has nothing to do with the prompt, and eolma should say so.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

START = datetime(2026, 9, 1, 9, 0, tzinfo=UTC)
PARTS = ["login page", "search index", "invoice export", "date picker", "photo upload", "settings menu", "mail queue", "price table"]
PARTS_KO = ["로그인 화면", "검색 색인", "송장 내보내기", "날짜 선택", "사진 올리기", "설정 메뉴", "메일 대기열", "가격표"]
SHORT = ["Explain how the {} works", "What does the {} do?", "{} 동작을 설명해 줘"]
LONG = ["Refactor the {} and add tests for every case", "Move the {} to the new layout, refactor and run all tests", "{} 구조를 바꾸고 테스트를 전부 추가해 줘"]


def line(kind: str, t: datetime, n: int, session: str, cwd: str, message: dict) -> dict:
    stamp = t.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {"type": kind, "uuid": f"{session}-{n}", "sessionId": session, "timestamp": stamp, "cwd": cwd, "isSidechain": False, "message": message}


def write(folder: Path, sessions: int = 40, per_session: int = 5, pattern: bool = True, seed: int = 1) -> int:
    dice = random.Random(seed)
    now, made = START, 0
    for s in range(sessions):
        name, project = f"session-{s:03}", dice.choice(["shop", "blog"])
        rows, n = [], 0
        for _ in range(per_session):
            long = dice.random() < 0.5
            k = dice.randrange(len(PARTS))
            text = dice.choice(LONG if long else SHORT)
            text = text.format(PARTS_KO[k] if any(ord(c) > 0x3000 for c in text) else PARTS[k])
            if not pattern:
                long = dice.random() < 0.5
            seconds = (600 if long else 30) * math.exp(dice.gauss(0, 0.4))
            output = round(seconds * 40)
            rows.append(line("user", now, n, name, f"/work/{project}", {"role": "user", "content": text}) | {"origin": {"kind": "human"}, "promptId": f"{name}-p{n}"})
            steps = 6 if long else 1
            for i in range(steps):
                now += timedelta(seconds=seconds / steps)
                usage = {"input_tokens": 10, "output_tokens": output // steps, "cache_creation_input_tokens": 2000, "cache_read_input_tokens": 30000}
                m = {"id": f"msg-{name}-{n}-{i}", "model": "claude-example", "role": "assistant", "usage": usage, "stop_reason": "end_turn" if i == steps - 1 else "tool_use"}
                for block in range(2):  # one line per block, same usage on each, as in real files
                    rows.append(line("assistant", now, n + 1 + 2 * i + block, name, f"/work/{project}", m | {"content": [{"type": "text", "text": "invented"}]}))
            n += 100
            made += 1
            now += timedelta(minutes=dice.uniform(1, 20))
        now += timedelta(hours=dice.uniform(1, 30))
        file = folder / project / f"{name}.jsonl"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return made


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Write an invented Claude Code history.")
    p.add_argument("folder", type=Path)
    p.add_argument("--no-pattern", action="store_true", help="make time independent of the prompt")
    a = p.parse_args()
    print(f"{write(a.folder, pattern=not a.no_pattern)} invented requests written to {a.folder}")
