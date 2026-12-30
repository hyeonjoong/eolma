# eolma

How long a Claude Code request will take and how many tokens it will use, estimated from your own past sessions.

Models are poor at this. In one study their estimates before a task were 4 to 7 times longer than the task really took ([arXiv 2604.00010](https://arxiv.org/abs/2604.00010)). Token use is hard to foresee too: on the same task, the most expensive run typically used twice as many tokens as the cheapest ([arXiv 2604.22750](https://arxiv.org/abs/2604.22750)). So eolma does not ask a model. It looks up what similar requests of yours took, gives a median with an 80% range, and checks on your own history how often such ranges were right.

The name is Korean for "how much".

[한국어 안내](https://github.com/hyeonjoong/eolma/blob/main/README.ko.md) | [Design notes (Korean)](https://github.com/hyeonjoong/eolma/blob/main/docs/planning.ko.md)

```
$ eolma "Explain how the search index works"
Time            about 33 s     80% range 19 s to 44 s
Tokens written  about 1.3K     80% range 773 to 1.8K
Tokens in all   about 33K      80% range 33K to 34K

From the 25 most similar of 200 finished requests.
On 160 past requests, time ranges made this way held the real time in 81%.

Closest past requests:
  2026-09-08     34 s     33K tokens  blog  (wording 100% alike, similar length)
  2026-09-26     52 s     34K tokens  shop  (wording 100% alike, similar length)
  2026-09-02     19 s     33K tokens  shop  (wording 100% alike, similar length)
```

This sample comes from the invented history in `examples/`, where the answer is known. Real work is less regular, so expect much wider ranges.

## Start

```bash
pip install git+https://github.com/hyeonjoong/eolma
```

```bash
eolma "Refactor the parser and add tests"
```

The first run reads all your sessions in `~/.claude/projects`. Later runs read only what changed. You need 20 finished requests before eolma gives a number.

| command | does |
|---|---|
| `eolma "prompt"` | estimate for a request, `-` reads it from standard input |
| `eolma check` | how good the estimates are on your own data |
| `eolma log` | past requests with time, tokens, tool calls, subagents, and whether you stopped or corrected them |
| `eolma index` | read the sessions again, change what is stored |
| `eolma connect` | show an estimate with every prompt in this project |
| `eolma disconnect` | stop showing it |

The first three and `index` take `--json`.

`connect` adds a UserPromptSubmit hook to `.claude/settings.local.json`, keeps your other settings and saves a copy of the old file. You then see one line per prompt:

```
eolma: about 33 s (80% range 19 s to 49 s), 33K tokens (33K to 34K)
```

The line is for you. It is not put into the conversation, so it does not steer the model.

To remove it, run `eolma disconnect` in the same project folder. It takes out only the entry of eolma. Do this before you uninstall eolma. The copy next to it, `settings.local.json.before-eolma`, is the file as it was before `connect`: do not commit it if your settings hold keys, and delete it when you no longer need it.

## Does it work on your data?

`eolma check` answers that. It walks through your history in the order you sent the requests and estimates each one only from requests that had ended before it was sent. The model that answered is not known at that point, so the check assumes the last one used in the project. This is the result for the invented history in `examples/`:

```
Time
  method                   typically off by  80% range held  range spans  range score
  similar requests                    x1.49             81%          x11         2.89
  median of the project               x4.40             86%          x50         4.45
  median of all requests              x4.62             86%          x51         4.28
  Similar requests beat the median of the project. They are used.
```

If looking at similar requests does not clearly beat a plain median, eolma says so and gives you the range of the plain median instead. This is decided separately for time, tokens written and tokens in all.

## How it works

1. Each request you typed becomes a record: project, model, working time, tokens by kind, tool calls, model turns, subagents, stopped or corrected.
2. Working time runs from your prompt to the last answer. Time spent waiting for your answer to a question, and silences over 15 minutes, are cut out. Background subagents count while they work, and overlapping work counts once.
3. Session files repeat the same usage on every line of one answer, copy old lines when a session is forked, and keep subagents in separate files. Each answer, request and subagent is counted once.
4. For a new prompt, the 25 closest finished requests are found by wording, length, project, place in the session and model. Korean is compared by two-letter pieces, so endings matter less.
5. The range is the 10% to 90% span of those requests, shifted by how far past ranges missed (split conformal prediction for quantiles, split by time).
6. Similar requests win only if their typical error is lower in 95% of resamples of whole sessions and their ranges score no worse.

## Privacy

Everything stays on your computer. The index in `~/.eolma` holds numbers, project folder names, session ids and salted hashes of words, not the prompts. The salt lies next to the index, so someone who has the folder could test whether a given word was used. `eolma index --keep-text` also stores the first 100 characters of each prompt and shows them in lists. `--no-keep-text` removes them. Set the variable `EOLMA_HOME` to use another folder.

## What was tested

- Hand-worked session files for repeated lines, forks, subagents, waits, silences, stopped requests and broken lines.
- An invented history with a known pattern: found, with 81% of 160 ranges holding the real time. The same history with the pattern removed: eolma reports that similar requests do not help and gives the plain median.
- The check itself: an independent calculation of the plain median gave the same share and error, and cutting off the end of the history left all earlier estimates unchanged.
- Reading was also tried on real session files. They are private, so no results from them are given here.
- One real Claude Code run with the hook: the person sees the line, and the model, when asked, said it had seen no estimate. The hook took about 0.1 s on a laptop with 200 past requests.

## Limits

- Ranges can be wide. Even in the invented history, which has a clear pattern, they span about x11 from end to end, and those of the plain median x50. A narrower range would be wrong more often.
- 80% is a goal over many requests, not a promise for each one. After a change of model or habits, it takes a while until ranges fit again. Look at `eolma check`.
- It sees the prompt and not the code. "Continue" looks the same whether two minutes or two hours are left. The second paper above found that agents which first explore the repository predicted their own usage best among the methods it compared.
- Stopped and failed requests are left out of the estimates, so the estimate is for a request that runs to its end.
- Time you took to answer a permission question cannot be told apart from a slow command, unless it was over 15 minutes. Tools that run silently for longer than that are cut short.
- A subagent that you continue in a later request still counts toward the request that started it.
- A message typed while the agent is still working is counted as part of the running request.
- "Corrected" is guessed from how your next message begins.
- Claude Code deletes old sessions, and eolma forgets them at the next update. You need 20 finished requests for an estimate, about 45 for a first check, and about 90 before similar requests can replace the plain median.
- Every update repeats the whole check, which compares each request with all earlier ones. With 200 requests this takes a moment, with 3,000 invented ones it took about 11 seconds of computing time, and more on a busy computer. The hook does this in the background.
- The weights for wording, length, project, place and model were chosen by hand on one person's history. They may not suit yours.
- Prompts sent by scripts with `claude -p` are left out unless you run `eolma index --headless`. Only Claude Code sessions are read.

## Related

[tarmac](https://github.com/codesarthak/tarmac) estimates the dollar cost of a prompt, with conformal ranges, from a model trained mainly on SWE-bench runs. eolma learns from your own sessions, covers time as well, and tests itself against a plain median.

## Development

```bash
pip install -e ".[test]"
```

```bash
pytest -n auto
```

No dependencies. MIT license.
