"""Stand-in for the `claude` executable: speaks the `claude -p --output-format json` contract.

It echoes what it received back in `result` so tests can check that the system
prompt, prompt and model reached the CLI, without asserting the flag spelling.
Set FAKE_CLAUDE_FAIL=1 to get the error shape the real CLI prints when it fails.
"""

import json
import os
import sys


def flag(name: str) -> str:
    args = sys.argv[1:]
    return args[args.index(name) + 1] if name in args else ""


def main() -> int:
    prompt = sys.stdin.read()
    model = flag("--model")
    if os.environ.get("FAKE_CLAUDE_FAIL"):
        sys.stdout.write(json.dumps({"type": "result", "is_error": True, "result": "Not logged in"}))
        return 1
    reply = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": json.dumps({"system": flag("--system-prompt"), "prompt": prompt, "model": model}),
        "total_cost_usd": 0.00042,
        "usage": {
            "input_tokens": 7,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 20,
            "output_tokens": 3,
        },
        "modelUsage": {model + "-20261201": {"inputTokens": 127, "outputTokens": 3}},
    }
    sys.stdout.write(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
