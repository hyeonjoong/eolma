# Changelog

## 0.1.1 (2026-12-30)

- Wrong result fixed: where the median of the project predicted best, a project with fewer than 5 finished requests got the median of all requests under the name "median of the project", with the range correction and the hit rate of the project method. It now gets the name, range and hit rate of the median of all requests.
- Wrong result fixed: slash commands are stored in tags, and eolma compared the tags too, so a new `/review` looked unlike earlier ones. They are now compared as typed. The first run after the update reads all sessions again and keeps your options.
- A long prompt made of hyphenated text could keep eolma and the hook busy for many seconds. Fixed.
- An update stopped halfway could leave an old index that counted as current. Fixed.
- New: `eolma disconnect` removes the hook and leaves your other settings.
- The check over 3,000 invented requests needs about 11 seconds of computing time instead of 53, with the same results.
- The help of `eolma index --from` now says that the folder is remembered.

## 0.1.0 (2026-12-30)

- Estimate of time and tokens for a prompt, from similar past Claude Code requests, with an 80% range.
- `eolma check`: time-ordered test against plain medians. The plain median is used where similar requests do not beat it.
- `eolma log`, `eolma index`, `--json`.
- `eolma connect`: a UserPromptSubmit hook that shows one line to the person.
