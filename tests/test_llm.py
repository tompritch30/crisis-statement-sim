import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from statement_sim.llm import (
    BackendError,
    CachedBackend,
    ClaudeCliBackend,
    CompletionRequest,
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


@pytest.mark.parametrize(
    "bad", [{"temprature": 0.2}, {"temperature": 1.5}, {"max_tokens": 0}, {"effort": "extreme"}]
)
def test_request_rejects_unknown_fields_and_out_of_range_values(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate({**make_request().model_dump(), **bad})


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


# --- CachedBackend ------------------------------------------------------------


def test_cache_serves_a_repeat_request_from_disk_without_calling_the_model(tmp_path: Path) -> None:
    fake = FakeBackend(reply="calm")
    first = CachedBackend(fake, cache_dir=tmp_path).complete(make_request())
    # A new process with a backend that would answer differently still gets the stored reply.
    later = CachedBackend(FakeBackend(reply="angry"), cache_dir=tmp_path).complete(make_request())
    assert later == first
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "b"},
        {"arm_id": "S2"},
        {"run": "main"},
        {"call_index": 1},
        {"attempt": 1},
        {"effort": "low"},
        {"json_schema": SCHEMA},
        {"system_prefix": "Shared rules."},
    ],
)
def test_any_change_to_the_request_misses_the_cache(tmp_path: Path, change: dict[str, object]) -> None:
    # Identical prompts in two runs, arms, calls or attempts must be separate model calls.
    fake = FakeBackend()
    cached = CachedBackend(fake, cache_dir=tmp_path)
    base = make_request().model_copy(update={"arm_id": "S1"})
    cached.complete(base)
    cached.complete(base.model_copy(update=change))
    assert len(fake.requests) == 2


def test_backends_do_not_share_cache_entries(tmp_path: Path) -> None:
    CachedBackend(FakeBackend(reply="from cli", name="cli"), cache_dir=tmp_path).complete(make_request())
    other = CachedBackend(FakeBackend(reply="from other", name="other"), cache_dir=tmp_path)
    assert other.complete(make_request()).text == "from other"


# --- ClaudeCliBackend (driven against a fake `claude` executable) -------------


@pytest.fixture
def cli(tmp_path: Path) -> ClaudeCliBackend:
    return ClaudeCliBackend(command=(sys.executable, str(FAKE_CLAUDE)), usage_log=tmp_path / "usage.jsonl")


def test_cli_backend_sends_the_request_from_a_fresh_empty_directory(cli: ClaudeCliBackend) -> None:
    request = make_request().model_copy(update={"effort": "low", "system_prefix": "Shared rules."})
    echoed = json.loads(cli.complete(request).text)
    assert echoed["system"] == f"Shared rules.\n{BOUNDARY}\nYou are persona 7."
    assert (echoed["prompt"], echoed["model"], echoed["effort"]) == (
        "How do you feel?",
        "claude-haiku-5-5",
        "low",
    )
    assert echoed["cwd_entries"] == []
    assert not Path(echoed["cwd"]).exists()
    assert echoed["disable_autoupdater"] == "1"


def test_cli_backend_reports_served_model_tokens_cost_and_one_usage_line_per_call(
    cli: ClaudeCliBackend, tmp_path: Path
) -> None:
    completion = cli.complete(make_request(call_index=0))
    cli.complete(make_request(call_index=1))
    assert (completion.backend, completion.model, completion.stop_reason) == (
        "claude-cli",
        "claude-haiku-5-5-20261201",
        "end_turn",
    )
    assert completion.input_tokens == 127  # 7 fresh + 100 cache-write + 20 cache-read
    assert completion.output_tokens == 3
    assert completion.cost_usd == pytest.approx(0.00042)
    assert [line["call_index"] for line in read_usage(tmp_path / "usage.jsonl")] == [0, 1]


def test_cli_backend_reads_the_version_afresh_each_time(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = cli.version
    monkeypatch.setenv("FAKE_CLAUDE_VERSION", "10.0.0 (Fake Claude)")
    assert (first, cli.version) == ("9.9.9 (Fake Claude)", "10.0.0 (Fake Claude)")


@pytest.mark.parametrize("models", ["", "claude-haiku-5-5,claude-sonnet-5-5"])
def test_cli_backend_refuses_to_guess_the_served_model(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch, models: str
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODELS", models)
    with pytest.raises(BackendError, match="models"):
        cli.complete(make_request())


def test_cli_backend_returns_the_structured_output_or_else_the_prose(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = make_request().model_copy(update={"json_schema": SCHEMA})
    assert json.loads(cli.complete(request).text) == {"schema_received": SCHEMA}
    # Observed live (2.1.289, unsatisfiable schema): subtype "success", is_error false,
    # no structured_output, the model's prose in `result`.
    monkeypatch.setenv("FAKE_CLAUDE_NO_OUTPUT", "1")
    assert (
        cli.complete(request.model_copy(update={"call_index": 1})).text == "I still can't submit the number."
    )


def test_cli_backend_passes_on_the_stop_reason(
    cli: ClaudeCliBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_STOP_REASON", "refusal")
    assert cli.complete(make_request()).stop_reason == "refusal"


@pytest.mark.parametrize(
    ("env", "update", "error", "message"),
    [
        ("FAKE_CLAUDE_FAIL", {}, BackendError, "Not logged in"),
        (None, {"temperature": 0.2}, UnsupportedSamplingError, "temperature"),
    ],
)
def test_a_failed_or_refused_call_raises_and_logs_no_usage(
    cli: ClaudeCliBackend,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: str | None,
    update: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    if env:
        monkeypatch.setenv(env, "1")
    with pytest.raises(error, match=message):
        cli.complete(make_request().model_copy(update=update))
    assert not (tmp_path / "usage.jsonl").exists()


def test_cli_timeout_is_a_backend_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SLEEP_S", "5")
    slow = ClaudeCliBackend(
        command=(sys.executable, str(FAKE_CLAUDE)), usage_log=tmp_path / "usage.jsonl", timeout_s=0.5
    )
    with pytest.raises(BackendError, match="timed out"):
        slow.complete(make_request())


def test_cache_hits_are_not_counted_as_usage(cli: ClaudeCliBackend, tmp_path: Path) -> None:
    cached = CachedBackend(cli, cache_dir=tmp_path / "cache")
    cached.complete(make_request())
    cached.complete(make_request())
    assert len(read_usage(tmp_path / "usage.jsonl")) == 1
