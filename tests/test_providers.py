import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from statement_sim import providers as pv
from statement_sim.config import Model
from statement_sim.prompt import BOUNDARY
from tests.fakes import FakeSdk, ns

PROPS = {"trust": {"type": "integer", "minimum": 0, "maximum": 10}, "why": {"type": "string", "maxLength": 9}}
SCHEMA = {"type": "object", "properties": PROPS, "required": ["trust", "why"], "additionalProperties": False}
STRIPPED = {**SCHEMA, "properties": {"trust": {"type": "integer"}, "why": {"type": "string"}}}
SPEC = Model(usd_per_mtok=(2, 10), cache_usd_per_mtok=(2.5, 0.1), output_tokens=1, max_output_tokens=900, effort="low")
FAKE_KEY = "sk-" + "proj-" + "Zq" * 20  # built, so the secret scan does not flag this file


def test_anthropic_adapter_sends_native_structured_output_and_prices_the_tokens() -> None:
    usage = ns(input_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=900, output_tokens=50)
    content = [ns(type="text", text='{"trust": 3}')]
    sdk = FakeSdk(ns(content=content, model="claude-sonnet-5-5", usage=usage, stop_reason="end_turn"))
    reply = pv.Anthropic("claude-sonnet-5-5", SPEC, sdk).ask(f"rules\n{BOUNDARY}\nme", "u", SCHEMA)
    assert sdk.kwargs["output_config"] == {"format": {"type": "json_schema", "schema": STRIPPED}, "effort": "low"}
    assert (sdk.kwargs["system"], sdk.kwargs["messages"]) == ("rules\nme", [{"role": "user", "content": "u"}])
    assert (sdk.kwargs["max_tokens"], "temperature" in sdk.kwargs) == (900, False)
    assert (reply.tokens, reply.cache_read_tokens) == ((1000, 50), 900)
    assert reply.cost_usd == pytest.approx((100 * 2 + 50 * 10 + 900 * 0.1) / 1e6)  # cache reads at their own price
    assert (reply.text, reply.model_served, reply.stop) == ('{"trust": 3}', "claude-sonnet-5-5", "end_turn")


@pytest.mark.parametrize(
    ("status", "content", "stop"),
    [("completed", "output_text", "completed"), ("completed", "refusal", "refusal"), ("incomplete", "x", "max_tokens")],
)
def test_openai_adapter_uses_a_strict_json_schema_and_types_refusals(status: str, content: str, stop: str) -> None:
    out = [ns(content=[ns(type=content)])]
    usage = ns(input_tokens=1000, output_tokens=5, input_tokens_details=ns(cached_tokens=600))
    response = ns(output=out, output_text="{}", model="gpt-6-luna-2026-11-20", status=status, usage=usage)
    sdk = FakeSdk(ns(**vars(response), incomplete_details=ns(reason="max_output_tokens")))
    reply = pv.OpenAI("gpt-6-luna", SPEC, sdk).ask("sys", "user", SCHEMA)
    fmt = {"type": "json_schema", "name": "answer", "schema": STRIPPED, "strict": True}
    assert sdk.kwargs["text"] == {"format": fmt}
    assert (sdk.kwargs["instructions"], sdk.kwargs["input"]) == ("sys", "user")
    assert (sdk.kwargs["reasoning"], sdk.kwargs["max_output_tokens"]) == ({"effort": "low"}, 900)
    assert reply.stop == stop
    assert pv.same_model(reply.model_served, "gpt-6-luna")
    # input_tokens includes the cached ones: 400 at the input price, 600 at the cache-read price.
    assert (reply.tokens, reply.cache_read_tokens) == ((1000, 5), 600)
    assert reply.cost_usd == pytest.approx((400 * 2 + 5 * 10 + 600 * 0.1) / 1e6)


@pytest.mark.parametrize(
    ("candidates", "block", "stop"),
    [([ns(finish_reason="FinishReason.STOP")], None, "FinishReason.STOP"), ([], None, "blocked"), ([], "X", "blocked")],
)
def test_gemini_adapter_bills_thinking_and_names_blocks(candidates: list[Any], block: str | None, stop: str) -> None:
    usage = ns(prompt_token_count=10, cached_content_token_count=4, candidates_token_count=5, thoughts_token_count=7)
    fb = ns(block_reason=block)
    sdk = FakeSdk(ns(text="{}", model_version="g", usage_metadata=usage, candidates=candidates, prompt_feedback=fb))
    reply = pv.Gemini("g", SPEC.model_copy(update={"thinking_level": "minimal"}), sdk).ask("sys", "user", SCHEMA)
    config = sdk.kwargs["config"]
    assert (config["system_instruction"], config["response_json_schema"]) == ("sys", STRIPPED)
    assert (config["response_mime_type"], sdk.kwargs["contents"]) == ("application/json", "user")
    assert (config["thinking_config"], config["max_output_tokens"]) == ({"thinking_level": "minimal"}, 900)
    assert (reply.tokens, reply.cache_read_tokens, reply.stop) == ((10, 12), 4, stop)
    assert reply.cost_usd == pytest.approx((6 * 2 + 12 * 10 + 4 * 0.1) / 1e6)  # prompt_token_count includes the cache


def test_a_prompt_over_the_context_window_is_a_named_failure() -> None:
    error = RuntimeError("Error code: 400 - prompt is too long: 250000 tokens > 200000 maximum")
    reply = pv.Anthropic("claude-sonnet-5-5", SPEC, FakeSdk(error=error)).ask("sys", "user", SCHEMA)
    assert (reply.stop, reply.text, reply.cost_usd) == ("context_exceeded", "", 0.0)


def _cli(stdout: dict[str, Any] | str, code: int = 0) -> tuple[list[dict[str, Any]], Any]:
    seen: list[dict[str, Any]] = []

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append({"args": args, **kwargs, "cwd_entries": kwargs["cwd"] and list(Path(kwargs["cwd"]).iterdir())})
        return subprocess.CompletedProcess(args, code, stdout if isinstance(stdout, str) else json.dumps(stdout), "")

    return seen, run


def test_cli_adapter_runs_isolated_with_the_full_schema_and_no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(var, FAKE_KEY)
    usage = {"input_tokens": 7, "cache_read_input_tokens": 20, "output_tokens": 3}
    out = {"is_error": False, "structured_output": {"trust": 3}, "total_cost_usd": 0.004, "stop_reason": "tool_use"}
    seen, run = _cli({**out, "usage": usage, "modelUsage": {"claude-sonnet-5-5": {}}})
    reply = pv.ClaudeCli("claude-sonnet-5-5", SPEC, run).ask("sys", "user", SCHEMA)
    args = seen[0]["args"]
    assert args[args.index("--json-schema") + 1] == json.dumps(SCHEMA)  # bounds kept: the CLI enforces them
    assert {"--safe-mode", "--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert (args[args.index("--tools") + 1], args[args.index("--effort") + 1]) == ("", "low")
    assert (seen[0]["input"], seen[0]["cwd_entries"], seen[0]["env"]["DISABLE_AUTOUPDATER"]) == ("user", [], "1")
    assert FAKE_KEY not in json.dumps(seen[0]["env"])  # the CLI bills the logged-in plan, never an API key
    assert seen[0]["env"]["PATH"]
    served: dict[str, Any] = {"model_served": "claude-sonnet-5-5", "cost_usd": 0.004, "tokens": (27, 3)}
    served["cache_read_tokens"] = 20
    assert reply == pv.Reply(text='{"trust": 3}', **served, stop="tool_use")


@pytest.mark.parametrize(
    "stdout",
    ["not json", {"is_error": True, "result": "Not logged in"}, {"is_error": False, "modelUsage": {"a": {}, "b": {}}}],
)
def test_cli_failures_raise(stdout: dict[str, Any] | str) -> None:
    _, run = _cli(stdout)
    with pytest.raises(pv.ProviderError):
        pv.ClaudeCli("claude-sonnet-5-5", SPEC, run).ask("sys", "user", SCHEMA)


def test_missing_key_skips_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(pv.MissingKeyError, match="OPENAI_API_KEY is not set: skipping openai:gpt-6-luna"):
        pv.make("openai:gpt-6-luna", SPEC)


def test_a_key_never_reaches_reprs_or_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    pytest.importorskip("openai")
    made = pv.make("openai:gpt-6-luna", SPEC)
    assert FAKE_KEY not in repr(made) + repr(vars(made).get("_spec"))
    leaky = pv.OpenAI("gpt-5-mini", SPEC, FakeSdk(error=RuntimeError(f"401 for key {FAKE_KEY} at header")))
    with pytest.raises(pv.ProviderError) as caught:
        leaky.ask("sys", "user", SCHEMA)
    assert FAKE_KEY not in str(caught.value)
    assert "[key]" in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


SAME = ("claude-sonnet-5-5", "claude-sonnet-5-5-20261201", "models/claude-sonnet-5-5")
OTHER = ("gpt-5-mini-2025-08-07", "claude-sonnet-5-5-mini", "claude-opus-5-5")


@pytest.mark.parametrize(("served", "same"), [*((s, True) for s in SAME), *((s, False) for s in OTHER)])
def test_only_the_requested_model_or_its_dated_snapshot_counts(served: str, same: bool) -> None:
    assert pv.same_model(served, "claude-sonnet-5-5") is same
