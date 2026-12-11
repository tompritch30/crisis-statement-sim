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
)
from tests.fakes import FakeBackend

FAKE_CLAUDE = Path(__file__).parent / "fake_claude.py"


def make_request(repeat_index: int = 0, prompt: str = "How do you feel?") -> CompletionRequest:
    return CompletionRequest(
        model="claude-haiku-5-5",
        system="You are persona 7.",
        prompt=prompt,
        max_tokens=64,
        repeat_index=repeat_index,
    )


def read_usage(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- CompletionRequest -------------------------------------------------------


def test_request_rejects_unknown_fields_so_typos_fail_loudly() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "temprature": 0.2})


def test_request_rejects_out_of_range_sampling_values() -> None:
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "temperature": 1.5})
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), "max_tokens": 0})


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


def test_each_repeat_is_a_separate_model_call(tmp_path: Path) -> None:
    fake = FakeBackend()
    cached = CachedBackend(fake, cache_dir=tmp_path)
    cached.complete(make_request(repeat_index=0))
    cached.complete(make_request(repeat_index=1))
    assert len(fake.requests) == 2


def test_any_change_to_the_request_misses_the_cache(tmp_path: Path) -> None:
    fake = FakeBackend()
    cached = CachedBackend(fake, cache_dir=tmp_path)
    cached.complete(make_request(prompt="a"))
    cached.complete(make_request(prompt="b"))
    assert len(fake.requests) == 2


def test_backends_do_not_share_cache_entries(tmp_path: Path) -> None:
    CachedBackend(FakeBackend(reply="from cli", name="cli"), cache_dir=tmp_path).complete(make_request())
    api = CachedBackend(FakeBackend(reply="from api", name="api"), cache_dir=tmp_path)
    assert api.complete(make_request()).text == "from api"


def test_cached_backend_reports_the_inner_backend_name(tmp_path: Path) -> None:
    assert CachedBackend(FakeBackend(name="cli"), cache_dir=tmp_path).name == "cli"


# --- ClaudeCliBackend (driven against a fake `claude` executable) -------------


@pytest.fixture
def cli(tmp_path: Path) -> ClaudeCliBackend:
    return ClaudeCliBackend(command=(sys.executable, str(FAKE_CLAUDE)), usage_log=tmp_path / "usage.jsonl")


def test_cli_backend_sends_system_prompt_prompt_and_model(cli: ClaudeCliBackend) -> None:
    completion = cli.complete(make_request())
    echoed = json.loads(completion.text)
    assert echoed == {
        "system": "You are persona 7.",
        "prompt": "How do you feel?",
        "model": "claude-haiku-5-5",
    }


def test_cli_backend_reports_resolved_model_tokens_and_cost(cli: ClaudeCliBackend) -> None:
    completion = cli.complete(make_request())
    assert completion.backend == "claude-cli"
    assert completion.model == "claude-haiku-5-5-20261201"
    assert completion.input_tokens == 127  # 7 fresh + 100 cache-write + 20 cache-read
    assert completion.output_tokens == 3
    assert completion.cost_usd == pytest.approx(0.00042)


def test_cli_backend_appends_one_usage_line_per_call(cli: ClaudeCliBackend, tmp_path: Path) -> None:
    cli.complete(make_request(repeat_index=0))
    cli.complete(make_request(repeat_index=1))
    lines = read_usage(tmp_path / "usage.jsonl")
    assert [line["repeat_index"] for line in lines] == [0, 1]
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

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _MessagesStub.received.append(body)
        reply = {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": body["model"] + "-20261201",
            "content": [{"type": "text", "text": "I feel reassured."}],
            "stop_reason": "end_turn",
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
    server = HTTPServer(("127.0.0.1", 0), _MessagesStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_api_backend_fails_clearly_without_a_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError, match="ANTHROPIC_API_KEY"):
        AnthropicApiBackend(usage_log=tmp_path / "usage.jsonl")


def test_api_backend_sends_sampling_params_and_parses_the_reply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, messages_stub: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    backend = AnthropicApiBackend(usage_log=tmp_path / "usage.jsonl", base_url=messages_stub)
    completion = backend.complete(make_request())

    sent = _MessagesStub.received[0]
    assert (sent["system"], sent["max_tokens"]) == ("You are persona 7.", 64)
    assert "temperature" not in sent  # current models return 400 on any sampling parameter
    assert sent["messages"] == [{"role": "user", "content": "How do you feel?"}]
    assert completion.text == "I feel reassured."
    assert (completion.input_tokens, completion.output_tokens) == (21, 5)
    assert completion.model == "claude-haiku-5-5-20261201"
    assert completion.backend == "anthropic-api"
    assert len(read_usage(tmp_path / "usage.jsonl")) == 1


def test_api_backend_refuses_a_temperature_before_calling_the_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, messages_stub: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    backend = AnthropicApiBackend(usage_log=tmp_path / "usage.jsonl", base_url=messages_stub)
    with pytest.raises(UnsupportedSamplingError):
        backend.complete(make_request().model_copy(update={"temperature": 0.2}))
    assert _MessagesStub.received == []
