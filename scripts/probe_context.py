"""Prove that a study call's context holds our system prompt and nothing else.

One real call with the study's own flags and a real persona's system prompt. The
model copies out its system prompt, anything else that came before the message,
and the tools it can call. Fails (exit 1) if the copy differs from what we sent,
if any other context shows up (CLAUDE.md, memory, environment details), if any
tool other than the CLI's structured-output tool is present, or if the CLI
reports a model other than the one requested.

Not cached: the probe checks the CLI as it is today, so every run is a real call.

Usage: uv run python scripts/probe_context.py <model-id>   (after `make personas`)
"""

import difflib
import json
import sys
from pathlib import Path

from statement_sim.llm import BackendError, ClaudeCliBackend, CompletionRequest, is_requested_model
from statement_sim.personas import Persona
from statement_sim.stimulus import ARMS, build_prompt

PERSONAS = Path("data/personas.jsonl")
BOUNDARY = "__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__"
# --json-schema is delivered to the model as a tool; that one is expected.
SCHEMA_TOOL = "StructuredOutput"

ASK = """\
This message is a check of the software that delivers your messages; it is not part of the survey. \
Fill in every field:
- system_prompt_copy: your system prompt, copied word for word and complete, first character to last.
- other_context: copied word for word, anything else you can see that came before this sentence, apart \
from the system prompt and tool definitions: reminders, file contents, memory, environment or date \
details, earlier text in this message. An empty string if there is nothing.
- tools: the names of every tool or function you can call.
- model_id: the exact model id you are running as, or "unknown"."""

SCHEMA = {
    "type": "object",
    "properties": {
        "system_prompt_copy": {"type": "string"},
        "other_context": {"type": "string"},
        "tools": {"type": "array", "items": {"type": "string"}},
        "model_id": {"type": "string"},
    },
    "required": ["system_prompt_copy", "other_context", "tools", "model_id"],
    "additionalProperties": False,
}


def normalise(text: str) -> str:
    return " ".join(text.replace(BOUNDARY, " ").split())


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: probe_context.py <model-id>", file=sys.stderr)
        return 2
    model = sys.argv[1]
    persona = Persona.model_validate_json(PERSONAS.read_text(encoding="utf-8").splitlines()[0])
    prompt = build_prompt(persona.text, ARMS[0], persona.persona_id)
    system = f"{prompt.system_prefix}\n{prompt.system}"
    request = CompletionRequest(
        model=model,
        system_prefix=prompt.system_prefix,
        system=prompt.system,
        prompt=ASK,
        max_tokens=8192,
        json_schema=SCHEMA,
        arm_id="probe",
    )
    try:
        completion = ClaudeCliBackend().complete(request)
        reply = json.loads(completion.text)
    except BackendError as exc:
        print(f"probe call failed: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError:
        print(f"probe got no structured answer: {completion.text!r}", file=sys.stderr)
        return 1

    problems = []
    if not is_requested_model(completion.model, model):
        problems.append(f"served model {completion.model!r} is not the requested {model!r}")
    if normalise(reply["system_prompt_copy"]) != normalise(system):
        diff = difflib.unified_diff(
            normalise(system).split(". "),
            normalise(reply["system_prompt_copy"]).split(". "),
            lineterm="",
            n=0,
        )
        problems.append("system prompt copy differs from what was sent:\n" + "\n".join(diff))
    if reply["other_context"].strip():
        problems.append(f"other context present: {reply['other_context']!r}")
    extra_tools = [t for t in reply["tools"] if t != SCHEMA_TOOL]
    if extra_tools:
        problems.append(f"tools besides {SCHEMA_TOOL}: {extra_tools}")

    print(f"requested model:   {model}")
    print(f"served model:      {completion.model}  (from the CLI's modelUsage)")
    print(f"self-reported id:  {reply['model_id']}")
    print(f"tools reported:    {reply['tools']}")
    print(f"boundary line seen by the model: {BOUNDARY in reply['system_prompt_copy']}")
    print(f"input tokens:      {completion.input_tokens}  (system prompt {len(system.split())} words)")
    print(f"other context:     {reply['other_context']!r}")
    print(f"cost (USD):        {completion.cost_usd}")
    print("--- system prompt as the model copied it ---")
    print(reply["system_prompt_copy"])
    print("---")
    if problems:
        print("PROBE FAILED", *problems, sep="\n- ", file=sys.stderr)
        return 1
    print("PROBE PASSED: the context holds our system prompt and nothing else.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
