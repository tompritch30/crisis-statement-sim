"""commit-msg hook: one short Conventional Commit subject, no body except trailers.

Usage: python scripts/check_commit_msg.py <path-to-commit-message-file>
"""

import re
import sys
from pathlib import Path

TYPES = "feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert"
MAX_SUBJECT = 50
SUBJECT = re.compile(rf"^({TYPES})(\([a-z0-9./-]+\))?!?: \S.*$")
TRAILER = re.compile(r"^(Co-Authored-By|Signed-off-by|Refs): \S")
# Messages git writes itself; rejecting them would block merges and reverts.
GIT_GENERATED = re.compile(r"^(Merge |Revert \"|fixup! |squash! )")


def check(message: str) -> str | None:
    """Return an error string, or None when the message is acceptable."""
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    subject = lines[0].strip() if lines else ""
    if GIT_GENERATED.match(subject):
        return None
    if not SUBJECT.match(subject) or len(subject) > MAX_SUBJECT:
        return (
            f"commit subject must be a Conventional Commit of at most {MAX_SUBJECT} characters: "
            f"{subject!r} (types: {TYPES.replace('|', ', ')})"
        )
    body = [line for line in lines[1:] if line.strip()]
    if any(not TRAILER.match(line) for line in body):
        return "commit body must be empty apart from trailers such as Co-Authored-By"
    return None


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check_commit_msg.py <message-file>", file=sys.stderr)
        return 2
    error = check(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
