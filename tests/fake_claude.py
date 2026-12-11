"""Stand-in for the `claude` executable: speaks the `claude -p --output-format json` contract.

It echoes what it received back in `result` so tests can check that the system
prompt, prompt, model, effort and working directory reached the CLI, without
asserting the flag spelling. With `--json-schema` it answers in `structured_output`
the way the real CLI does, echoing the schema it was given. `--version` prints a version.

Environment switches:
- FAKE_CLAUDE_FAIL=1: the error shape the real CLI prints when it fails.
- FAKE_CLAUDE_NO_OUTPUT=1: a schema run that ends without `structured_output`, the
  shape seen live when the model cannot or will not fill the schema.
- FAKE_CLAUDE_MODELS="a,b": the model ids reported in `modelUsage` ("" for none).
- FAKE_CLAUDE_STOP_REASON: the reported `stop_reason` (default "end_turn").
- FAKE_CLAUDE_SLEEP_S: seconds to hang before answering.
- FAKE_CLAUDE_VERSION: what `--version` prints.
"""

import json
import os
import sys
import time


def flag(name: str) -> str:
    args = sys.argv[1:]
    return args[args.index(name) + 1] if name in args else ""


def main() -> int:
    if "--version" in sys.argv[1:]:
        sys.stdout.write(os.environ.get("FAKE_CLAUDE_VERSION", "9.9.9 (Fake Claude)") + "\n")
        return 0
    prompt = sys.stdin.read()
    time.sleep(float(os.environ.get("FAKE_CLAUDE_SLEEP_S", "0")))
    model = flag("--model")
    if os.environ.get("FAKE_CLAUDE_FAIL"):
        sys.stdout.write(json.dumps({"type": "result", "is_error": True, "result": "Not logged in"}))
        return 1
    models = os.environ.get("FAKE_CLAUDE_MODELS", model + "-20261201")
    echo = {
        "system": flag("--system-prompt"),
        "prompt": prompt,
        "model": model,
        "effort": flag("--effort"),
        "cwd": os.getcwd(),
        "cwd_entries": os.listdir("."),
        "disable_autoupdater": os.environ.get("DISABLE_AUTOUPDATER"),
    }
    reply: dict[str, object] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "stop_reason": os.environ.get("FAKE_CLAUDE_STOP_REASON", "end_turn"),
        "result": json.dumps(echo),
        "total_cost_usd": 0.00042,
        "usage": {
            "input_tokens": 7,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 20,
            "output_tokens": 3,
        },
        "modelUsage": {m: {"inputTokens": 127, "outputTokens": 3} for m in models.split(",") if m},
    }
    if flag("--json-schema"):
        if os.environ.get("FAKE_CLAUDE_NO_OUTPUT"):
            reply["result"] = "I still can't submit the number."
        else:
            reply["structured_output"] = {"schema_received": json.loads(flag("--json-schema"))}
    sys.stdout.write(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
