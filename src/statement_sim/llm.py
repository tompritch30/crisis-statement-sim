"""The model boundary: one request in, one completion out, whatever is behind it.

`Backend` is the seam the rest of the study codes against. Real backends append
one JSON line per model call to a usage log so spend is auditable;
`CachedBackend` makes reruns free and reproducible.
"""

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import anthropic
from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_USAGE_LOG = Path("data/usage.jsonl")
DEFAULT_CACHE_DIR = Path("data/cache")


class CompletionRequest(BaseModel):
    """Everything that determines a model reply.

    `repeat_index` is never sent to the model. It exists so repeats of the same
    persona and arm are distinct cache entries, i.e. independent samples.

    `temperature` must stay None for the backends here: since API version
    2026-10-21 the Messages API rejects sampling parameters on every model, the
    installed SDK no longer accepts them, and the CLI has no flag. Repeats vary
    at the model's default sampling. Backends refuse a set value rather than
    silently dropping it, so no run claims a temperature it did not use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    system: str
    prompt: str = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int = Field(gt=0)
    repeat_index: int = Field(default=0, ge=0)


class Completion(BaseModel):
    """A model reply. `model` is the id the backend reports, which may be more specific than requested."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float | None = None
    backend: str


class Backend(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, request: CompletionRequest) -> Completion: ...


class BackendError(RuntimeError):
    """The model call failed; the message carries what the backend reported."""


class MissingApiKeyError(BackendError):
    pass


class UnsupportedSamplingError(ValueError):
    """The request sets a sampling parameter no current backend can apply."""


def _reject_temperature(request: CompletionRequest, backend: str) -> None:
    if request.temperature is not None:
        raise UnsupportedSamplingError(
            f"{backend} cannot apply temperature={request.temperature}: current Claude models reject "
            "sampling parameters. Leave CompletionRequest.temperature as None."
        )


def _append_usage(path: Path, request: CompletionRequest, completion: Completion, latency_s: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": completion.backend,
        "model": completion.model,
        "repeat_index": request.repeat_index,
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "cost_usd": completion.cost_usd,
        "latency_s": round(latency_s, 3),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


class _CliUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class _CliResult(BaseModel):
    """The parts of `claude -p --output-format json` we use. Other fields are ignored on
    purpose: the CLI adds fields between releases and none of them change a reply."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    is_error: bool
    result: str = ""
    total_cost_usd: float | None = None
    usage: _CliUsage = _CliUsage()
    model_usage: dict[str, Any] = Field(default_factory=dict, alias="modelUsage")


class ClaudeCliBackend:
    """Calls the owner's logged-in Claude Code headless (`claude -p`), billed to that subscription.

    Known difference from the API backend: the CLI has no max_tokens flag, so
    `request.max_tokens` is NOT applied (it still keys the cache); the reply
    length is Claude Code's default. Effort and thinking also run at CLI defaults.
    `--safe-mode` keeps the owner's CLAUDE.md, skills, hooks and MCP servers out
    of the persona's context; `--tools ""` gives the model no tools.
    `input_tokens` counts fresh, cache-write and cache-read prompt tokens together.
    """

    name = "claude-cli"

    def __init__(
        self,
        command: Sequence[str] = ("claude",),
        usage_log: Path = DEFAULT_USAGE_LOG,
        timeout_s: float = 600.0,
    ) -> None:
        self._command = tuple(command)
        self._usage_log = usage_log
        self._timeout_s = timeout_s

    def complete(self, request: CompletionRequest) -> Completion:
        _reject_temperature(request, self.name)
        args = [
            *self._command,
            "-p",
            "--safe-mode",
            "--no-session-persistence",
            "--model",
            request.model,
            "--output-format",
            "json",
            "--tools",
            "",
            "--system-prompt",
            request.system,
        ]
        started = time.monotonic()
        proc = subprocess.run(
            args, input=request.prompt, capture_output=True, text=True, timeout=self._timeout_s, check=False
        )
        latency_s = time.monotonic() - started
        try:
            parsed = _CliResult.model_validate_json(proc.stdout)
        except ValidationError as exc:
            raise BackendError(
                f"claude CLI exited {proc.returncode} without a JSON result; "
                f"stderr: {proc.stderr.strip()[:500]!r}; stdout: {proc.stdout.strip()[:500]!r}"
            ) from exc
        if proc.returncode != 0 or parsed.is_error:
            raise BackendError(f"claude CLI exited {proc.returncode}: {parsed.result or proc.stderr.strip()}")

        usage = parsed.usage
        completion = Completion(
            text=parsed.result,
            model=next(iter(parsed.model_usage), request.model),
            input_tokens=usage.input_tokens
            + usage.cache_creation_input_tokens
            + usage.cache_read_input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=parsed.total_cost_usd,
            backend=self.name,
        )
        _append_usage(self._usage_log, request, completion, latency_s)
        return completion


class AnthropicApiBackend:
    """Calls the Messages API with the key in ANTHROPIC_API_KEY. Applies max_tokens.

    On current models thinking is on by default and counts against max_tokens,
    so a small max_tokens can cut a reply short. `cost_usd` is left None:
    prices change, and tokens in the usage log are the record.
    """

    name = "anthropic-api"

    def __init__(self, usage_log: Path = DEFAULT_USAGE_LOG, base_url: str | None = None) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise MissingApiKeyError(
                "ANTHROPIC_API_KEY is not set. Export it in your shell (never commit it), "
                "or use ClaudeCliBackend to run on the logged-in Claude Code subscription."
            )
        self._client = anthropic.Anthropic(api_key=api_key, base_url=base_url)
        self._usage_log = usage_log

    def complete(self, request: CompletionRequest) -> Completion:
        _reject_temperature(request, self.name)
        started = time.monotonic()
        try:
            message = self._client.messages.create(
                model=request.model,
                system=request.system,
                messages=[{"role": "user", "content": request.prompt}],
                max_tokens=request.max_tokens,
            )
        except anthropic.APIError as exc:
            raise BackendError(f"Anthropic API call failed: {exc}") from exc
        latency_s = time.monotonic() - started
        completion = Completion(
            text="".join(block.text for block in message.content if block.type == "text"),
            model=message.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cost_usd=None,
            backend=self.name,
        )
        _append_usage(self._usage_log, request, completion, latency_s)
        return completion


class CachedBackend:
    """Wraps a backend with a disk cache keyed by backend name and the full request.

    A hit returns the stored Completion and makes no model call, so it is not
    written to the usage log.
    """

    def __init__(self, inner: Backend, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        self._inner = inner
        self._cache_dir = cache_dir

    @property
    def name(self) -> str:
        return self._inner.name

    def complete(self, request: CompletionRequest) -> Completion:
        key = hashlib.sha256(f"{self._inner.name}\n{request.model_dump_json()}".encode()).hexdigest()
        path = self._cache_dir / f"{key}.json"
        if path.exists():
            return Completion.model_validate_json(path.read_text(encoding="utf-8"))
        completion = self._inner.complete(request)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        # Write then rename: an interrupted run never leaves a half-written entry that reads as a hit.
        tmp = path.with_suffix(".tmp")
        tmp.write_text(completion.model_dump_json(), encoding="utf-8")
        tmp.replace(path)
        return completion
