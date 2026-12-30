"""Turn a prompt into numbers and salted word hashes. The prompt itself is not kept."""

from __future__ import annotations

import hashlib
import math
import re

READ_CHARS, MAX_WORDS = 6000, 300
# Words that only glue a sentence together would make every prompt look like every other.
GLUE = set("the a an of to in on for and or is are be it this that with as at by from please can you i we my me do if so not but then".split())


def words(text: str) -> list[str]:
    """English words, and two-letter pieces of Korean words so that endings and particles matter less."""
    text = re.sub(r"https?://\S+", " urllink ", text[:READ_CHARS].lower())
    out = [w for w in re.findall(r"[a-z][a-z0-9_]+", text) if w not in GLUE]
    for run in re.findall(r"[\uac00-\ud7a3]+", text):
        out += [run[i : i + 2] for i in range(len(run) - 1)] or [run]
    return list(dict.fromkeys(out))[:MAX_WORDS]


def hashed(word: str, salt: str) -> int:
    return int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=5, key=salt.encode("ascii")).digest(), "big")


def features(text: str, salt: str) -> dict:
    hangul = len(re.findall(r"[\uac00-\ud7a3]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return {
        "chars": len(text),
        "lines": text.count("\n") + 1,
        "links": len(re.findall(r"https?://", text)),
        "paths": len(re.findall(r"(?:^|[\s\"'`(])(?:~|\.{1,2})?/?[\w.-]+/[\w./-]+|(?<![\w-])[\w-]+\.(?:py|js|ts|tsx|md|json|html|css|csv|docx|pdf|xlsx|toml|rs|go|java)\b", text)),
        "question": text.rstrip().endswith("?"),
        "korean": hangul > latin / 3,
        "words": sorted(hashed(w, salt) for w in words(text)),
    }


def likeness(a: dict, b: dict) -> float:
    """0 to 1: how alike two prompts are in wording and in length."""
    x, y = a["_set"], b["_set"]
    same = len(x & y) / math.sqrt(len(x) * len(y)) if x and y else 0.0
    size = (min(a["chars"], b["chars"]) + 20) / (max(a["chars"], b["chars"]) + 20)
    return 0.7 * same + 0.3 * size
