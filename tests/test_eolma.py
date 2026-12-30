import importlib.util
import io
import json
import math
import random
import subprocess
import time
from pathlib import Path

import pytest

from eolma import cli, hook, model, store
from eolma.features import features, words
from eolma.transcripts import combine, read_session, read_subagent

spec = importlib.util.spec_from_file_location("make_history", Path(__file__).parent.parent / "examples" / "make_history.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


def at(seconds):
    return f"2026-10-01T{9 + seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}.000Z"


def typed(t, text, uid, **more):
    return {"type": "user", "uuid": uid, "promptId": f"p-{uid}", "timestamp": at(t), "cwd": "/work/shop", "origin": {"kind": "human"}, "message": {"role": "user", "content": text}} | more


def said(t, mid, out=100, stop="end_turn", content=None, **usage):
    use = {"input_tokens": 1, "output_tokens": out, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 1000} | usage
    m = {"id": mid, "model": "claude-x", "usage": use, "stop_reason": stop, "content": content or [{"type": "text", "text": "ok"}]}
    return {"type": "assistant", "uuid": f"{mid}-{t}", "timestamp": at(t), "message": m}


def tool(tid, name="Bash"):
    return [{"type": "tool_use", "id": tid, "name": name, "input": {}}]


def got(t, tid):
    return {"type": "user", "uuid": f"r-{tid}", "promptId": "p-a", "timestamp": at(t), "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "content": "x"}]}}


def put(file, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return file


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("EOLMA_HOME", str(tmp_path / "index"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))


def one(tmp_path, rows, **kw):
    return combine(read_session(put(tmp_path / "p" / "s.jsonl", rows), "k", **kw), [])


def test_usage_repeated_on_each_line_counts_once(tmp_path):
    rows = [typed(0, "fix it", "a"), said(10, "m1", 50, "tool_use", tool("t1")), said(11, "m1", 50, "tool_use", tool("t2")), got(20, "t1"), got(22, "t2"), said(30, "m2", 70)]
    (r,) = one(tmp_path, rows)
    assert r["tokens"] == {"input": 2, "output": 120, "cache_write": 20, "cache_read": 2000}
    assert (r["seconds"], r["tools"], r["turns"], r["finished"], r["project"], r["model"]) == (30.0, 2, 2, True, "shop", "claude-x")


def test_waiting_for_the_person_is_not_work(tmp_path):
    rows = [typed(0, "plan it", "a"), said(10, "m1", stop="tool_use", content=tool("q", "AskUserQuestion")), got(310, "q"), said(330, "m2"), typed(900, "next", "b"), said(905, "m3")]
    first, second = one(tmp_path, rows)
    assert first["seconds"] == 30.0  # 10 before the question, 20 after the answer
    assert second["seconds"] == 5.0


def test_long_silence_is_not_work(tmp_path):
    rows = [typed(0, "go", "a"), said(10, "m1", stop="tool_use", content=tool("t")), got(5010, "t"), said(5030, "m2")]
    assert one(tmp_path, rows)[0]["seconds"] == 30.0


def test_background_report_continues_the_same_request(tmp_path):
    note = typed(100, "<task-notification>done</task-notification>", "n", origin={"kind": "task-notification"})
    (r,) = one(tmp_path, [typed(0, "go", "a"), said(10, "m1"), note, said(125, "m2")])
    assert r["seconds"] == 35.0 and r["tokens"]["output"] == 200


def test_interrupted_corrected_and_unfinished(tmp_path):
    rows = [typed(0, "go", "a"), said(5, "m1", stop="tool_use"), typed(6, "[Request interrupted by user]", "x")]
    rows += [typed(10, "아니 그거 말고", "b"), said(15, "m2"), typed(20, "thanks", "c"), said(25, "m3", stop="tool_use")]
    a, b, c = one(tmp_path, rows)
    assert (a["interrupted"], a["corrected"], a["finished"]) == (True, True, False)
    assert (b["interrupted"], b["corrected"], b["finished"]) == (False, False, True)
    assert c["finished"] is False
    assert [r["seconds"] for r in model.usable([a, b, c])] == [5.0]


def test_rows_nobody_typed_are_left_out(tmp_path):
    rows = [typed(0, "summary", "s", isCompactSummary=True), typed(1, "meta", "m", isMeta=True), typed(2, "<local-command-stdout>x</local-command-stdout>", "l"), said(3, "m0")]
    script = [typed(10, "run by a script", "h", entrypoint="sdk-cli", origin=None), said(20, "m1")]
    assert one(tmp_path, rows + script) == []
    assert len(one(tmp_path, rows + script, headless=True)) == 1


def test_forked_copy_counts_once_and_the_fuller_copy_wins(tmp_path):
    start = [typed(0, "go", "a"), said(10, "m1", stop="tool_use")]
    put(tmp_path / "p" / "one.jsonl", start)
    put(tmp_path / "p" / "two.jsonl", [*start, said(20, "m2"), typed(30, "more", "b"), said(40, "m3")])
    found = [r for f in sorted((tmp_path / "p").glob("*.jsonl")) for r in read_session(f, "k")]
    out = combine(found, [])
    assert [(r["id"], r["tokens"]["output"], r["seconds"]) for r in out] == [("a", 200, 20.0), ("b", 100, 10.0)]


def test_subagent_is_added_once_and_overlapping_time_is_not_doubled(tmp_path):
    main = read_session(put(tmp_path / "p" / "s.jsonl", [typed(0, "go", "a"), said(10, "m1", stop="tool_use"), said(60, "m2")]), "k")
    helper = put(tmp_path / "p" / "s" / "subagents" / "agent-1.jsonl", [typed(20, "task", "z", promptId="p-a", agentId="1"), said(80, "s1", 500)])
    a = read_subagent(helper)
    (r,) = combine(main, [a, dict(a)])
    assert r["seconds"] == 80.0  # 0 to 60 and 20 to 80 together
    assert r["tokens"]["output"] == 700 and r["agents"] == 1 and r["end"] - r["at"] == 80


def test_broken_lines_do_not_stop_reading(tmp_path):
    f = put(tmp_path / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    with f.open("a", encoding="utf-8") as h:
        h.write('{"type": "user", "mess\n[1]\n{"type":"assistant","message":{"content":7}}\n')
    assert read_session(f, "k")[0]["tokens"]["output"] == 100


def test_words_ignore_korean_endings_and_glue():
    assert words("Please fix the parser") == ["fix", "parser"]
    assert set(words("파일을")) & set(words("파일이")) == {"파일"}
    f = features("파일을 고쳐 줘 src/a.py https://x.y/z ?", "k")
    assert f["korean"] and f["question"] and f["links"] == 1 and f["paths"] >= 1
    assert all(isinstance(w, int) for w in f["words"])
    assert features("parser", "k")["words"] != features("parser", "other")["words"]


def test_spread_and_margin_by_hand():
    assert model.spread([float(x) for x in range(1, 11)]) == (1.0, 5.0, 9.0)
    assert model.spread([1.0, 2.0, 3.0], [1, 1, 8]) == (1.0, 3.0, 3.0)
    assert model.margin([float(x) for x in range(1, 20)]) == 18.0  # ceil(20 * 0.9) = 18th of 19
    assert model.margin([1.0, 2.0]) == 2.0
    assert model.range_score(5, 1, 3) == pytest.approx(2 + 2 / 0.1)
    assert model.range_score(2, 1, 3) == 2


def fake(i, seconds, text="go", start=None, end=None, session=None):
    start = i * 1000 if start is None else start
    r = {"id": str(i), "at": start, "end": end or start + seconds, "project": "p", "session": session or f"s{i // 3}", "nth": 1, "model": "m"}
    return r | {"finished": True, "interrupted": False, "corrected": False, "seconds": seconds, "tokens": {"input": 0, "output": 10, "cache_write": 0, "cache_read": 0}, "f": features(text, "k")}


def test_check_never_uses_a_request_that_had_not_ended():
    # The 21st request ends only after all others were sent. Its huge time must not reach any earlier or parallel estimate.
    rows = [fake(i, 10) for i in range(60)]
    rows[20] = fake(20, 1e6, end=1e9)
    steps = model.replay(model.prepare(rows))
    assert len(steps) == 40
    for s in steps:
        if s["range"]["overall"]:
            assert s["range"]["overall"]["seconds"] == pytest.approx((math.log(10),) * 3)


def test_constant_history_gives_the_constant():
    c = model.evaluate(model.prepare([fake(i, 60) for i in range(100)]))
    m = c["targets"]["seconds"]["methods"]["overall"]
    assert c["scored"] == 60 and m["coverage"] == 1.0 and m["off_by"] == pytest.approx(1) and m["width"] == pytest.approx(1)
    assert c["targets"]["seconds"]["beats_baseline"] is False


def build(tmp_path, **kw):
    history.write(tmp_path / "src", **kw)
    return store.update(tmp_path / "src")


def test_known_pattern_is_found(tmp_path, capsys):
    index = build(tmp_path)
    c = index["check"]
    s = c["targets"]["seconds"]
    assert len(index["records"]) == 200 and c["scored"] == 160
    assert s["beats_baseline"] and s["use"] == "similar"
    assert 0.73 <= s["methods"]["similar"]["coverage"] <= 0.88
    assert s["methods"]["similar"]["off_by"] < 1.7 < 3 < s["methods"]["overall"]["off_by"]
    short = cli.guess("Explain how the mail queue works", index, "shop")["estimate"]["seconds"]
    long = cli.guess("Refactor the mail queue and add tests for every case", index, "shop")["estimate"]["seconds"]
    ko = cli.guess("메일 대기열 구조를 바꾸고 테스트를 전부 추가해 줘", index, "shop")["estimate"]["seconds"]
    assert 20 < short["median"] < 45 and 400 < long["median"] < 900 and 400 < ko["median"] < 900
    assert short["low"] < short["median"] < short["high"] < long["median"]
    assert cli.main(["check"]) == 0
    assert "Similar requests beat" in capsys.readouterr().out


def test_no_pattern_says_so_and_gives_the_baseline(tmp_path, capsys):
    index = build(tmp_path, pattern=False)
    assert not any(t["beats_baseline"] for t in index["check"]["targets"].values())
    a = cli.guess("Explain how the mail queue works", index, "shop")["estimate"]
    b = cli.guess("Refactor the mail queue and add tests", index, "shop")["estimate"]
    assert a == b  # the prompt makes no difference any more
    assert cli.main(["Refactor the mail queue"]) == 0
    assert "did not predict better than a plain median" in capsys.readouterr().out
    assert cli.main(["check"]) == 0
    assert "do not clearly beat" in capsys.readouterr().out


def test_chance_does_not_often_look_like_skill(tmp_path):
    wins = 0
    for seed in range(8):
        rows = []
        history.write(tmp_path / str(seed), sessions=24, pattern=False, seed=seed + 10)
        for f in sorted((tmp_path / str(seed)).glob("*/*.jsonl")):
            rows += read_session(f, "k")
        c = model.evaluate(model.prepare(model.usable(combine(rows, []))))
        wins += c["targets"]["seconds"]["beats_baseline"]
    assert wins <= 1


def test_text_is_stored_only_when_allowed(tmp_path, capsys):
    history.write(tmp_path / "src", sessions=8)
    store.update(tmp_path / "src")
    stored = "".join(f.read_text(encoding="utf-8") for f in store.home().glob("*.json"))
    assert "Refactor" not in stored and "설명해" not in stored
    assert cli.main(["index", "--keep-text"]) == 0
    assert "first 100 characters" in capsys.readouterr().out
    assert "Refactor" in (store.home() / "index.json").read_text(encoding="utf-8")
    assert cli.main(["index", "--no-keep-text"]) == 0
    assert "Refactor" not in "".join(f.read_text(encoding="utf-8") for f in store.home().glob("*"))


def test_update_reads_changed_files_and_forgets_removed_ones(tmp_path):
    src = tmp_path / "src"
    f = put(src / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    g = put(src / "p" / "t.jsonl", [typed(50, "go", "b"), said(55, "m2")])
    assert len(store.update(src)["records"]) == 2
    put(f, [typed(0, "go", "a"), said(5, "m1"), typed(20, "more", "c"), said(27, "m3")])
    assert [r["seconds"] for r in store.update()["records"]] == [5.0, 7.0, 5.0]
    g.unlink()
    assert len(store.update()["records"]) == 2


def test_little_history_gives_no_number(tmp_path, capsys):
    put(tmp_path / "claude" / "projects" / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    assert cli.main(["do it"]) == 0
    assert capsys.readouterr().out.strip() == "Not enough history for an estimate: 1 finished requests, 20 needed."
    assert cli.main(["check"]) == 0
    assert "Not enough history to check" in capsys.readouterr().out


def test_few_checks_are_called_too_early(tmp_path, capsys):
    build(tmp_path, sessions=12)
    assert cli.main(["Refactor the mail queue"]) == 0
    out = capsys.readouterr().out
    assert "Too early to tell" in out and "did not predict better" not in out
    assert cli.main(["check"]) == 0
    assert "Too few to tell (50 needed)" in capsys.readouterr().out


def test_log_shows_hand_counted_numbers(tmp_path, capsys):
    put(tmp_path / "claude" / "projects" / "p" / "s.jsonl", [typed(0, "go", "a"), said(125, "m1", 2500, content=tool("t")), typed(200, "wrong, redo", "b"), said(205, "m2")])
    assert cli.main(["log"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[2:] == ["2", "min", "2.5K", "3.5K", "1", "0", "shop", "(corrected)"]
    assert cli.main(["log", "--json", "-n", "1"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["seconds"] == 5.0 and row["tokens"]["cache_read"] == 1000 and "text" not in row


def test_missing_sessions_and_empty_prompt(capsys):
    assert cli.main(["check"]) == 1
    assert "No Claude Code sessions found" in capsys.readouterr().err


@pytest.mark.parametrize("seconds,text", [(0.2, "1 s"), (59, "59 s"), (59.7, "1 min"), (3569, "59 min"), (3570, "1.0 h"), (5400, "1.5 h")])
def test_span(seconds, text):
    assert cli.span(seconds) == text


@pytest.mark.parametrize("n,text", [(950, "950"), (999.6, "1.0K"), (1000, "1.0K"), (12345, "12K"), (999999, "1.0M"), (2.5e6, "2.5M"), (5.7e9, "5.7B")])
def test_count(n, text):
    assert cli.count(n) == text


def ask_hook(monkeypatch, capsysbinary, data):
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(json.dumps(data).encode("utf-8")), encoding="utf-8"))
    code = hook.main()
    return code, capsysbinary.readouterr().out.decode("utf-8")


def test_hook_shows_the_same_numbers_as_the_command(tmp_path, monkeypatch, capsysbinary):
    started = []
    monkeypatch.setattr(hook, "refresh", lambda: started.append(1))
    code, out = ask_hook(monkeypatch, capsysbinary, {"prompt": "go", "cwd": "/work/shop"})
    assert code == 0 and "in the background" in json.loads(out)["systemMessage"]
    index = build(tmp_path)
    text = "Refactor the 메일 queue"
    code, out = ask_hook(monkeypatch, capsysbinary, {"prompt": text, "cwd": "/work/shop", "session_id": "new"})
    e = cli.guess(text, index, "shop")["estimate"]
    line = json.loads(out)["systemMessage"]
    assert code == 0 and f"about {cli.show('seconds', e['seconds']['median'])} (80% range {cli.show('seconds', e['seconds']['low'])} to" in line
    assert ask_hook(monkeypatch, capsysbinary, {"prompt": "<task-notification>x"}) == (0, "")
    assert len(started) == 3


def test_hook_refresh_is_not_started_twice(monkeypatch):
    calls = []
    monkeypatch.setattr(hook.subprocess, "Popen", lambda *a, **k: calls.append(a))
    hook.refresh()
    hook.refresh()
    assert len(calls) == 1


def test_connect_keeps_other_settings(tmp_path):
    f = tmp_path / ".claude" / "settings.local.json"
    f.parent.mkdir()
    f.write_text('{"model": "x", "hooks": {"UserPromptSubmit": [{"hooks": []}]}}', encoding="utf-8")
    assert hook.connect(f) is True and hook.connect(f) is False
    d = json.loads(f.read_text(encoding="utf-8"))
    assert d["model"] == "x" and len(d["hooks"]["UserPromptSubmit"]) == 2
    assert (f.parent / "settings.local.json.before-eolma").exists()
    f.write_text("{broken", encoding="utf-8")
    with pytest.raises(store.EolmaError):
        hook.connect(f)
    assert f.read_text(encoding="utf-8") == "{broken"


def test_stale_index_is_read_again(tmp_path, monkeypatch):
    src = tmp_path / "claude" / "projects"
    put(src / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    assert len(cli.fresh()["records"]) == 1
    put(src / "p" / "t.jsonl", [typed(9, "go", "b"), said(15, "m2")])
    assert len(cli.fresh()["records"]) == 1
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + cli.STALE + 1)
    assert len(cli.fresh()["records"]) == 2


def test_check_does_not_know_which_model_will_answer():
    # Only the model tells short from long, and it changes at random. A new prompt cannot know it, so nothing may be won.
    dice = random.Random(1)
    rows = []
    for i in range(150):
        slow = dice.random() < 0.5
        rows.append(fake(i, (1000 if slow else 10) * math.exp(dice.gauss(0, 0.2)), start=i * 10000) | {"model": "slow" if slow else "fast"})
    c = model.evaluate(model.prepare(rows))["targets"]["seconds"]
    assert c["beats_baseline"] is False and c["methods"]["similar"]["off_by"] > 3


def test_relative_source_works_from_another_folder(tmp_path, monkeypatch):
    put(tmp_path / "demo" / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path)
    store.update(Path("demo"))
    monkeypatch.chdir(tmp_path / "other")
    assert len(store.update()["records"]) == 1


def test_odd_values_skip_one_file_and_are_reported(tmp_path, capsys):
    odd = said(5, "m1")
    odd["message"]["usage"] = "none"
    put(tmp_path / "src" / "p" / "odd.jsonl", [typed(0, "go", "a"), odd])
    put(tmp_path / "src" / "p" / "good.jsonl", [typed(0, "go", "b"), said(5, "m2")])
    index = store.update(tmp_path / "src")
    assert (len(index["records"]), index["unread"]) == (1, 1)
    assert cli.main(["check"]) == 0
    assert "1 files could not be read." in capsys.readouterr().out


def test_half_a_letter_in_a_prompt_can_be_stored(tmp_path):
    f = tmp_path / "src" / "p" / "s.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in [typed(0, "cut \ud83d", "a"), said(5, "m1")]), encoding="utf-8")
    assert store.update(tmp_path / "src", keep_text=True)["records"][0]["seconds"] == 5.0
    assert store.load()["records"][0]["text"] == "cut ?"


def test_background_update_ignores_modules_in_the_project_folder(tmp_path, monkeypatch):
    calls = []
    with monkeypatch.context() as m:
        m.setattr(hook.subprocess, "Popen", lambda args, **k: calls.append(args))
        hook.refresh()
    (tmp_path / "secrets.py").write_text("raise SystemExit('project code was run')", encoding="utf-8")
    put(tmp_path / "claude" / "projects" / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    done = subprocess.run(calls[0], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    assert (done.returncode, done.stdout) == (0, "1 requests from 1 files, 1 ran to their end. Prompt text is not kept.\n"), done.stderr


@pytest.mark.parametrize("found", ["/a b/bin/eolma", "C:\\x\\Scripts\\eolma.EXE", None])
def test_connect_changes_nothing_but_its_own_entry(tmp_path, monkeypatch, found):
    monkeypatch.setattr(hook.shutil, "which", lambda name: found)
    mine = {"hooks": [{"type": "command", "command": "/x/eolma-notes/run.sh"}]}
    before = {"env": {"KEY": "값"}, "permissions": {"allow": ["Bash(ls)"]}, "hooks": {"Stop": [{"hooks": []}], "UserPromptSubmit": [mine]}}
    f = tmp_path / "settings.json"
    f.write_text(json.dumps(before), encoding="utf-8")
    f.chmod(0o600)
    assert hook.connect(f) is True and hook.connect(f) is False
    copy = tmp_path / "settings.json.before-eolma"
    assert json.loads(copy.read_text(encoding="utf-8")) == before and copy.stat().st_mode == f.stat().st_mode
    after = json.loads(f.read_text(encoding="utf-8"))
    entry = after["hooks"]["UserPromptSubmit"].pop()
    assert after == before and entry["hooks"][0]["command"].endswith(" hook")


def test_unusable_path_gives_a_message(tmp_path, capsys):
    assert cli.main(["connect", "--settings", str(tmp_path)]) == 1
    assert capsys.readouterr().err.startswith("eolma: ")


def test_new_project_gets_the_median_of_all_requests_under_its_own_name(tmp_path):
    # Two projects with very different times and meaningless prompts: the median of the project is the best method.
    dice = random.Random(3)
    rows = [fake(i, (30 if i // 3 % 2 else 3000) * math.exp(dice.gauss(0, 0.3))) | {"project": "quick" if i // 3 % 2 else "slow"} for i in range(150)]
    for r in rows:
        r["end"] = r["at"] + 1
    check = model.evaluate(model.prepare(rows))
    index = {"records": rows, "check": check, "salt": "k"}
    seconds = check["targets"]["seconds"]
    assert seconds["use"] == "project"
    known = cli.guess("anything", index, "quick")["estimate"]["seconds"]
    assert known["method"] == "project" and 25 < known["median"] < 36 and known["high"] < 100
    g = cli.guess("anything", index, "never seen")
    new, every = g["estimate"]["seconds"], [math.log(r["seconds"]) for r in rows]
    lo, mid, hi = model.spread(every)
    assert new["method"] == "overall" and new["held"] == seconds["methods"]["overall"]["coverage"]
    assert new["median"] == pytest.approx(math.exp(mid))
    assert new["low"] == pytest.approx(math.exp(lo - seconds["shift"]["overall"][0]))
    assert new["high"] == pytest.approx(math.exp(hi + seconds["shift"]["overall"][1]))
    assert "this is the median of all requests, whatever" in cli.estimate_text(g)


def test_slash_command_is_compared_as_typed(tmp_path):
    stored = "<command-message>review</command-message>\n<command-name>/review</command-name>\n<command-args>the parser</command-args>"
    (r,) = one(tmp_path, [typed(0, stored, "a"), said(5, "m1")], keep_text=True)
    assert r["text"] == "/review the parser" and r["f"] == features("/review the parser", "k")
    (r,) = one(tmp_path, [typed(0, "<command-name>/review</command-name>", "a"), said(5, "m1")], keep_text=True)
    assert r["text"] == "/review"
    (r,) = one(tmp_path, [typed(0, "what is <command-name>x</command-name>?", "a"), said(5, "m1")], keep_text=True)
    assert r["text"] == "what is <command-name>x</command-name>?"


@pytest.mark.parametrize("piece", ["a-", "a/", "a.", "-", "a", " ", "\n", "1:", "<command-name>"])
def test_long_prompts_do_not_hang(piece):
    begin = time.process_time()
    features(piece * (200_000 // len(piece)), "k")
    assert time.process_time() - begin < 2


def test_replay_gives_the_same_as_the_plain_calculation():
    # Requests of several sessions overlap here, and some end after many later ones have begun.
    dice = random.Random(5)
    words = ["fix the parser", "write tests", "explain it", "fix tests", "go"]
    rows = []
    for i in range(130):
        length = 10 * math.exp(dice.gauss(3, 1.5))
        rows.append(fake(i, length, dice.choice(words), start=i * 100) | {"project": dice.choice("abc"), "nth": dice.randrange(1, 9), "model": dice.choice("xy")})
    model.prepare(rows)
    steps = {s["at"]: s for s in model.replay(rows)}
    done: list = []
    for i, new in enumerate(rows):
        past = [r for r in rows[:i] if r["end"] < new["at"]]
        if len(past) < model.MIN_PAST:
            assert new["at"] not in steps
            continue
        asked = new | {"model": model.last_model(past, new["project"])}
        near = sorted(past, key=lambda r: -model.closeness(asked, r))[: model.SIMILAR]
        mine = [r for r in past if r["project"] == new["project"]]
        groups = {"similar": near, "project": mine if len(mine) >= model.MIN_PROJECT else past, "overall": past}
        step, known = {}, [d for d in done if d[0] < new["at"]]
        for m, group in groups.items():
            weights = [model.closeness(asked, r) for r in group] if m == "similar" else [1.0] * len(group)
            lo, mid, hi = model.spread([r["_y"]["seconds"] for r in group], weights)
            step[m] = (lo - new["_y"]["seconds"], new["_y"]["seconds"] - hi)
            assert steps[new["at"]]["miss"][m]["seconds"] == pytest.approx(step[m])
            if len(known) >= model.MIN_MISSES:
                a, b = (model.margin([d[1][m][end] for d in known]) for end in (0, 1))
                assert steps[new["at"]]["range"][m]["seconds"] == pytest.approx((min(lo - a, mid), mid, max(hi + b, mid)))
        done.append((new["end"], step))
    assert len(done) == len(steps) > 80 and any(s["range"]["similar"] for s in steps.values())


@pytest.mark.parametrize("found", ["/a b/bin/eolma", "C:\\x\\Scripts\\eolma.EXE", None])
def test_disconnect_undoes_connect_and_nothing_else(tmp_path, monkeypatch, capsys, found):
    monkeypatch.setattr(hook.shutil, "which", lambda name: found)
    other = {"type": "command", "command": "/x/eolma-notes/run.sh"}
    f = tmp_path / "settings.json"
    for before in ({}, {"model": "x"}, {"env": {"KEY": "값"}, "hooks": {"Stop": [{"hooks": []}], "UserPromptSubmit": [{"hooks": []}, {"hooks": [other]}]}}):
        f.write_text(json.dumps(before), encoding="utf-8")
        assert cli.main(["connect", "--settings", str(f)]) == 0
        assert json.loads(f.read_text(encoding="utf-8")) != before
        assert cli.main(["disconnect", "--settings", str(f)]) == 0
        assert "Removed from" in capsys.readouterr().out
        assert json.loads(f.read_text(encoding="utf-8")) == before
    text = f.read_text(encoding="utf-8")
    assert cli.main(["disconnect", "--settings", str(f)]) == 0
    assert "There is no eolma hook" in capsys.readouterr().out and f.read_text(encoding="utf-8") == text
    mine = {"type": "command", "command": '"/x/eolma" hook'}
    f.write_text(json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [other, mine]}]}}), encoding="utf-8")
    assert hook.disconnect(f) is True
    assert json.loads(f.read_text(encoding="utf-8")) == {"hooks": {"UserPromptSubmit": [{"hooks": [other]}]}}
    f.write_text("{broken", encoding="utf-8")
    assert cli.main(["disconnect", "--settings", str(f)]) == 1 and f.read_text(encoding="utf-8") == "{broken"
    assert hook.disconnect(tmp_path / "none.json") is False and not (tmp_path / "none.json").exists()


def test_index_of_an_older_version_is_made_again_with_the_same_options(tmp_path):
    put(tmp_path / "src" / "p" / "s.jsonl", [typed(0, "<command-name>/review</command-name>", "a"), said(5, "m1")])
    salt = store.update(tmp_path / "src", keep_text=True)["salt"]
    for name in ("index.json", "files.json"):
        d = json.loads((store.home() / name).read_text(encoding="utf-8")) | {"version": "0.1.0"}
        if name == "files.json":
            del d["version"]  # 0.1.0 did not write one
            d["files"]["p/s.jsonl"]["found"][0]["text"] = "old reading"
        (store.home() / name).write_text(json.dumps(d), encoding="utf-8")
    assert store.load() == {}
    index = cli.fresh()
    assert (index["records"][0]["text"], index["salt"], index["options"]["keep_text"]) == ("/review", salt, True)


def test_update_stopped_between_its_two_files_is_repeated(tmp_path, monkeypatch):
    f = put(tmp_path / "src" / "p" / "s.jsonl", [typed(0, "go", "a"), said(5, "m1")])
    store.update(tmp_path / "src")
    put(f, [typed(0, "go", "a"), said(5, "m1"), typed(20, "more", "c"), said(27, "m3")])
    save, calls = store._save, []

    def stop_after_one(name, data):
        if calls:
            raise KeyboardInterrupt
        calls.append(name)
        save(name, data)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(store, "_save", stop_after_one)
        store.update()
    assert len(store.update()["records"]) == 2
