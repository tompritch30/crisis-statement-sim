import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import ValidationError

from statement_sim.llm import (
    AnthropicApiBackend,
    BackendError,
    CachedBackend,
    ClaudeCliBackend,
    CompletionRequest,
    MissingApiKeyError,
    UnsupportedSamplingError,
    is_requested_model,
)
from tests.fakes import FakeBackend

FAKE_CLAUDE = Path(__file__).parent / "fake_claude.py"
SCHEMA = {"type": "object", "properties": {"trust": {"type": "integer"}}, "required": ["trust"]}
BOUNDARY = "__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__"


def make_request(call_index: int = 0, prompt: str = "How do you feel?") -> CompletionRequest:
    return CompletionRequest(
        model="claude-haiku-5-5",
        system="You are persona 7.",
        prompt=prompt,
        max_tokens=64,
        call_index=call_index,
    )


def read_usage(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- CompletionRequest -------------------------------------------------------


def test_request_rejects_unknown_fields_so_typos_fail_loudly() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "temprature": 0.2})


def test_request_rejects_out_of_range_values() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "temperature": 1.5})
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "max_tokens": 0})
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "effort": "extreme"})


@pytest.mark.parametrize(
    ("served", "same"),
    [
        ("claude-sonnet-5-5", True),
        ("claude-sonnet-5-5-20261201", True),
        ("claude-opus-5-5", False),
        ("claude-sonnet-5-5-mini", False),
        ("claude-sonnet-5", False),
    ],
)
def test_only_the_pinned_id_or_its_dated_snapshot_counts_as_the_requested_model(
    served: str, same: bool
) -> None:
    assert is_requested_model(served, "claude-sonnet-5-5") is same


def test_request_is_immutable() -> None:
    request = make_request()
    with pytest.raises(ValidationError):
        request.prompt = "changed"  # type: ignore[misc]


# --- CachedBackend ------------------------------------------------------------


def test_cache_serves_a_repeat_request_without_calling_the_model(tmp_path: Path) -> None:
    fake = FakeBackend(reply="calm")
    cached = CachedBackend(fake, cache_dir=tmp_path)
    first = cached.complete(make_request())
    second = cached.complete(make_request())
    assert second == first
    assert len(fake.requests) == 1


def test_cache_survives_a_new_process(tmp_path: Path) -> None:
    CachedBackend(FakeBackend(reply="calm"), cache_dir=tmp_path).complete(make_request())
    later = CachedBackend(FakeBackend(reply="angry"), cache_dir=tmp_path)
    assert later.complete(make_request()).text == "calm"


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "b"},
        {"arm_id": "S2"},
        {"call_index": 1},
        {"attempt": 1},
        {"effort": "low"},
        {"json_schema": SCHEMA},
        {"system_prefix": "Shared rules."},
    ],
)
def test_any_change_to_the_request_misses_the_cache(tmp_path: Path, change: dict[str, object]) -> None:
    # Identical prompts in two arms, two calls or two attempts must be separate model calls.
    fake = FakeBackend()
    cached = CachedBackend(fake, cache_dir=tmp_path)
    base = make_request().model_copy(update={"arm_id": "S1"})
    cached.complete(base)
    cached.complete(base.model_copy(update=change))
    assert len(fake.requests) == 2


def test_backends_do_not_share_cache_entries(tmp_path: Path) -> None:
    CachedBackend(FakeBackend(reply="from cli", name="cli"), cache_dir=tmp_path).complete(make_request())
    api = CachedBackend(FakeBackend(reply="from api", name="api"), cache_dir=tmp_path)
    assert api.complete(make_request()).text == "from api"


def test_cached_backend_reports_the_inner_backend_name_and_version(tmp_path: Path) -> None:
    cached = CachedBackend(FakeBackend(name="cli"), cache_dir=tmp_path)
    assert (cached.name, cached.version) == ("cli", FakeBackend().version)


# --- ClaudeCliBackend (driven against a fake `claude` executable) -------------


@pytest.fixture
def cli(tmp_path: Path) -> ClaudeCliBackend:
    return ClaudeCliBackend(command=(sys.executable, str(FAKE_CLAUDE)), usage_log=tmp_path / "usage.jsonl")


def test_cli_backend_sends_system_prompt_prompt_model_and_effort(cli: ClaudeCliBackend) -> None:
    echoed = json.loads(cli.complete(make_request().model_copy(update={"effort": "low"})).text)
    assert (echoed["system"], echoed["prompt"]) == ("You are persona 7.", "How do you feel?")
    assert (echoed["model"], echoed["effort"]) == ("claude-haiku-5-5", "low")


def test_cli_backend_marks_where_the_shared_system_text_ends(cli: ClaudeCliBackend) -> None:
    request = make_request().model_copy(update={"system_prefix": "Shared rules."})
    echoed = json.loads(cli.complete(request).text)
    assert echoed["system"] == f"Shared rules.\n{BOUNDARY}\nYou are persona 7."


def test_cli_timeout_is_a_backend_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SLEEP_S", "5")
    slow = ClaudeCliBackend(
        command=(sys.executable, str(FAKE_CLAUDE)), usage_log=tmp_path / "usage.jsonl", timeout_s=0.5
    )
    with pytest.raises(BackendError, match="timed out"):
        slow.complete(make_request())


def test_cli_backend_reports_the_cli_version(cli: ClaudeCliBackend) -> None:
    assert cli.version == "9.9.9 (Fake Claude)"


def test_cli_backend_passes_on_the_stop_reason(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.complete(make_request()).stop_reason == "end_turn"
    monkeypatch.setenv("FAKE_CLAUDE_STOP_REASON", "refusal")
    assert cli.complete(make_request(call_index=1)).stop_reason == "refusal"


def test_cli_backend_runs_in_a_fresh_empty_directory(cli: ClaudeCliBackend) -> None:
    echoed = json.loads(cli.complete(make_request()).text)
    assert echoed["cwd_entries"] == []
    assert Path(echoed["cwd"]) != Path.cwd()
    assert not Path(echoed["cwd"]).exists()


def test_cli_backend_reports_resolved_model_tokens_and_cost(cli: ClaudeCliBackend) -> None:
    completion = cli.complete(make_request())
    assert completion.backend == "claude-cli"
    assert completion.model == "claude-haiku-5-5-20261201"
    assert completion.input_tokens == 127  # 7 fresh + 100 cache-write + 20 cache-read
    assert completion.output_tokens == 3
    assert completion.cost_usd == pytest.approx(0.00042)


@pytest.mark.parametrize("models", ["", "claude-haiku-5-5,claude-sonnet-5-5"])
def test_cli_backend_refuses_to_guess_the_served_model(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch, models: str
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODELS", models)
    with pytest.raises(BackendError, match="models"):
        cli.complete(make_request())


def test_cli_backend_returns_the_structured_output_as_the_reply(cli: ClaudeCliBackend) -> None:
    completion = cli.complete(make_request().model_copy(update={"json_schema": SCHEMA}))
    assert json.loads(completion.text) == {"schema_received": SCHEMA}


def test_cli_backend_returns_the_prose_when_a_schema_run_ends_without_output(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Observed live (2.1.289, unsatisfiable schema): subtype "success", is_error false,
    # no structured_output, the model's prose in `result`.
    monkeypatch.setenv("FAKE_CLAUDE_NO_OUTPUT", "1")
    completion = cli.complete(make_request().model_copy(update={"json_schema": SCHEMA}))
    assert completion.text == "I still can't submit the number."


def test_cli_backend_appends_one_usage_line_per_call(cli: ClaudeCliBackend, tmp_path: Path) -> None:
    cli.complete(make_request(call_index=0))
    cli.complete(make_request(call_index=1))
    lines = read_usage(tmp_path / "usage.jsonl")
    assert [line["call_index"] for line in lines] == [0, 1]
    assert all(line["backend"] == "claude-cli" and line["output_tokens"] == 3 for line in lines)


def test_cli_backend_refuses_a_temperature_it_cannot_apply(cli: ClaudeCliBackend, tmp_path: Path) -> None:
    with pytest.raises(UnsupportedSamplingError):
        cli.complete(make_request().model_copy(update={"temperature": 0.2}))
    assert not (tmp_path / "usage.jsonl").exists()


def test_cli_failure_raises_with_the_cli_message(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", "1")
    with pytest.raises(BackendError, match="Not logged in"):
        cli.complete(make_request())
    assert not (tmp_path / "usage.jsonl").exists()


def test_cache_hits_are_not_counted_as_usage(cli: ClaudeCliBackend, tmp_path: Path) -> None:
    cached = CachedBackend(cli, cache_dir=tmp_path / "cache")
    cached.complete(make_request())
    cached.complete(make_request())
    assert len(read_usage(tmp_path / "usage.jsonl")) == 1


# --- AnthropicApiBackend (driven against a local HTTP stand-in for the API) ----


class _MessagesStub(BaseHTTPRequestHandler):
    received: ClassVar[list[dict[str, object]]] = []
    stop_reason: ClassVar[str] = "end_turn"

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _MessagesStub.received.append(body)
        reply = {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": body["model"] + "-20261201",
            "content": [{"type": "text", "text": "I feel reassured."}],
            "stop_reason": _MessagesStub.stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 21, "output_tokens": 5},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        """Keep test output quiet."""


@pytest.fixture
def messages_stub() -> Iterator[str]:
    _MessagesStub.received = []
    _MessagesStub.stop_reason = "end_turn"
    server = HTTPServer(("127.0.0.1", 0), _MessagesStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, messages_stub: str) -> AnthropicApiBackend:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    return AnthropicApiBackend(usage_log=tmp_path / "usage.jsonl", base_url=messages_stub)


def test_api_backend_fails_clearly_without_a_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError, match="ANTHROPIC_API_KEY"):
        AnthropicApiBackend(usage_log=tmp_path / "usage.jsonl")


def test_api_backend_sends_the_request_and_parses_the_reply(api: AnthropicApiBackend, tmp_path: Path) -> None:
    completion = api.complete(make_request())

    sent = _MessagesStub.received[0]
    assert (sent["system"], sent["max_tokens"]) == ("You are persona 7.", 64)
    assert "temperature" not in sent  # current models return 400 on any sampling parameter
    assert "output_config" not in sent
    assert sent["messages"] == [{"role": "user", "content": "How do you feel?"}]
    assert completion.text == "I feel reassured."
    assert (completion.input_tokens, completion.output_tokens) == (21, 5)
    assert completion.model == "claude-haiku-5-5-20261201"
    assert completion.backend == "anthropic-api"
    assert len(read_usage(tmp_path / "usage.jsonl")) == 1


def test_api_backend_applies_effort_and_schema(api: AnthropicApiBackend) -> None:
    api.complete(make_request().model_copy(update={"effort": "low", "json_schema": SCHEMA}))
    assert _MessagesStub.received[0]["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }


def test_api_backend_sends_the_schema_without_range_and_length_limits(api: AnthropicApiBackend) -> None:
    bounded = {
        "type": "object",
        "properties": {
            "trust": {"type": "integer", "minimum": 0, "maximum": 10},
            "note": {"type": "string", "minLength": 1, "maxLength": 500},
            "action": {"type": "string", "enum": ["a", "b"]},
        },
        "required": ["trust", "note", "action"],
        "additionalProperties": False,
    }
    api.complete(make_request().model_copy(update={"json_schema": bounded}))
    sent = _MessagesStub.received[0]["output_config"]["format"]["schema"]  # type: ignore[index]
    assert sent["properties"] == {
        "trust": {"type": "integer"},
        "note": {"type": "string"},
        "action": {"type": "string", "enum": ["a", "b"]},
    }
    assert (sent["required"], sent["additionalProperties"]) == (["trust", "note", "action"], False)


def test_api_backend_sends_shared_system_text_without_the_cli_boundary(api: AnthropicApiBackend) -> None:
    api.complete(make_request().model_copy(update={"system_prefix": "Shared rules."}))
    assert _MessagesStub.received[0]["system"] == "Shared rules.\nYou are persona 7."


def test_api_backend_passes_on_the_stop_reason(api: AnthropicApiBackend) -> None:
    _MessagesStub.stop_reason = "refusal"
    assert api.complete(make_request()).stop_reason == "refusal"


def test_api_backend_refuses_a_temperature_before_calling_the_api(api: AnthropicApiBackend) -> None:
    with pytest.raises(UnsupportedSamplingError):
        api.complete(make_request().model_copy(update={"temperature": 0.2}))
    assert _MessagesStub.received == []


def test_cli_backend_turns_the_autoupdater_off_and_keeps_the_environment(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_STOP_REASON", "refusal")
    completion = cli.complete(make_request())
    assert json.loads(completion.text)["disable_autoupdater"] == "1"
    assert completion.stop_reason == "refusal"


def test_cli_backend_reads_the_version_afresh_each_time(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = cli.version
    monkeypatch.setenv("FAKE_CLAUDE_VERSION", "10.0.0 (Fake Claude)")
    assert (first, cli.version) == ("9.9.9 (Fake Claude)", "10.0.0 (Fake Claude)")
