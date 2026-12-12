"""Two gates on text that leaves this machine: secrets everywhere, private paths in results.

`python -m statement_sim.leaks FILE...` checks files for secrets (the pre-commit hook and CI
pass every tracked file). Hits name the file, line and kind, never the matched text.
"""

import json
import re
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

SECRETS = {
    "Anthropic key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "OpenAI-style key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    "AWS access key id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "bearer token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*"),
    "key assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|access[_-]?token|password)\b[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-/+]{16,}"
    ),
}
# No user-name pattern: on CI the user is "runner", which matched "runner-up" in v1's results.
PRIVATE = {
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
    **{f"{p} path": re.compile(p) for p in ("/home/", "/tmp/", "/Users/", "/mnt/", "/root/")},
    "Windows drive path": re.compile(r"\b[A-Za-z]:\\"),
    "WSL path": re.compile(r"[\\/]{2}wsl", re.IGNORECASE),
    "home directory": re.compile(re.escape(str(Path.home()))),
    "temp directory": re.compile(re.escape(tempfile.gettempdir())),
}


def _strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def find(name: str, text: str, patterns: dict[str, re.Pattern[str]]) -> list[str]:
    """`<name>:<line>: <kind>` per hit. A JSON line is checked on its decoded strings, so JSON
    escapes can neither hide a match nor fake one."""
    hits = []
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            strings = [line, *_strings(json.loads(line))]
        except json.JSONDecodeError:
            strings = [line]
        hits += [f"{name}:{number}: {kind}" for kind, p in patterns.items() if any(p.search(s) for s in strings)]
    return hits


def main(paths: list[str]) -> int:
    hits = []
    for path in paths:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue  # binary files (charts) and deleted paths
        hits += find(path, text, SECRETS)
    for hit in hits:
        print(f"possible secret: {hit}", file=sys.stderr)  # noqa: T201
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
