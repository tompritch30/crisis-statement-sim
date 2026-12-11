"""One tiny real call through CachedBackend(ClaudeCliBackend) to prove the plumbing.

Run from the repo root: uv run python scripts/smoke_cli.py
"""

import sys

from statement_sim.llm import BackendError, CachedBackend, ClaudeCliBackend, CompletionRequest


def main() -> int:
    request = CompletionRequest(
        model="claude-haiku-5-5",
        system="You are a terse assistant.",
        prompt="Reply with the single word: ok",
        max_tokens=16,
    )
    backend = CachedBackend(ClaudeCliBackend())
    try:
        completion = backend.complete(request)
    except BackendError as exc:
        print(f"smoke call failed: {exc}", file=sys.stderr)
        return 1
    print(completion.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
