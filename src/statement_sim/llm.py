"""The model boundary: one request in, one completion out, whatever is behind it.

`Backend` is the seam the rest of the study codes against. Real backends append
one JSON line per model call to a usage log so spend is auditable;
`CachedBackend` makes reruns free and reproducible.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_USAGE_LOG = Path("data/usage.jsonl")
DEFAULT_CACHE_DIR = Path("data/cache")

# Part of every cache key and every raw record. Bump it when the way a backend calls
# the model changes (flags, working directory), so replies from the old harness are
# never reused or mistaken for new ones.
HARNESS_VERSION = "2"

# Claude Code (2.1.275+) caches the system text above a line holding only this marker
# separately and strips the line before the model sees it.
_CLI_CACHE_BOUNDARY = "__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class CompletionRequest(BaseModel):
    """Everything that determines a model reply.

    The system prompt is `system_prefix` (text shared by every call, which backends
    may cache separately) followed by `system`.

    `run`, `arm_id`, `call_index` and `attempt` are never sent to the model. They make
    each run, each cell of the study (arm, call) and each retry its own cache entry, so
    identical prompts in different runs, arms or calls stay independent samples (and
    a main run never reuses a pilot reply).

    `json_schema`, when set, asks the backend to constrain the reply to that schema;
    the reply text is then the JSON object.

    `temperature` must stay None: current Claude models reject sampling parameters
    and the CLI has no flag for them. Repeats vary at the model's default sampling.
    The backend refuses a set value rather than silently dropping it, so no run
    claims a temperature it did not use. `max_tokens` keys the cache but the CLI
    cannot apply it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    system_prefix: str = ""
    system: str
    prompt: str = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int = Field(gt=0)
    effort: Effort | None = None
    json_schema: dict[str, Any] | None = None
    run: str | None = None
    arm_id: str | None = None
    call_index: int = Field(default=0, ge=0)
    attempt: int = Field(default=0, ge=0)


class Completion(BaseModel):
    """A model reply. `model` is the id the backend reports, which may be more specific than requested.

    `stop_reason` is the backend's own ("end_turn", "refusal", "max_tokens", ...), None if unknown.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    model: str
    stop_reason: str | None = None
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float | None = None
    backend: str


class Backend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def complete(self, request: CompletionRequest) -> Completion: ...


class BackendError(RuntimeError):
    """The model call failed; the message carries what the backend reported."""


class UnsupportedSamplingError(ValueError):
    """The request sets a sampling parameter no current backend can apply."""


def is_requested_model(served: str, requested: str) -> bool:
    """A dated snapshot of the pinned id (`<id>-YYYYMMDD`) is the same model; anything else is not."""
    return re.fullmatch(re.escape(requested) + r"(-\d{8})?", served) is not None


def _reject_temperature(request: CompletionRequest, backend: str) -> None:
    if request.temperature is not None:
        raise UnsupportedSamplingError(
            f"{backend} cannot apply temperature={request.temperature}: current Claude models reject "
            "sampling parameters. Leave CompletionRequest.temperature as None."
        )


# The runner calls backends from several threads; one writer at a time keeps lines whole.
_USAGE_LOCK = threading.Lock()


def _append_usage(path: Path, request: CompletionRequest, completion: Completion, latency_s: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": completion.backend,
        "model": completion.model,
        "effort": request.effort,
        "run": request.run,
        "arm_id": request.arm_id,
        "call_index": request.call_index,
        "attempt": request.attempt,
        "stop_reason": completion.stop_reason,
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "cost_usd": completion.cost_usd,
        "latency_s": round(latency_s, 3),
    }
    with _USAGE_LOCK, path.open("a", encoding="utf-8") as f:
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
    stop_reason: str | None = None
    structured_output: dict[str, Any] | None = None
    total_cost_usd: float | None = None
    usage: _CliUsage = _CliUsage()
    model_usage: dict[str, Any] = Field(default_factory=dict, alias="modelUsage")


def _cli_env() -> dict[str, str]:
    """The caller's environment with the CLI's self-update off: a run must use one version
    throughout. The rest is kept because the CLI needs HOME and PATH to find its login."""
    return {**os.environ, "DISABLE_AUTOUPDATER": "1"}


class ClaudeCliBackend:
    """Calls a logged-in Claude Code CLI headless (`claude -p`).

    Isolation, checked by a probe call (docs/DECISIONS.md row 8): `--system-prompt` replaces Claude
    Code's own prompt, `--safe-mode` keeps the local user's CLAUDE.md, memory, skills, hooks
    and MCP servers out (without it ~6,700 tokens of them reach every call),
    `--strict-mcp-config` and `--tools ""` leave the model no tools, and each call runs
    in a fresh empty directory so no project files are discovered. The probe found the
    CLI still adds an environment block and an account reminder (2.1.289).

    With `json_schema` the CLI enforces the schema and returns the object in
    `structured_output`, which becomes the reply text. A run that ends without it (seen
    live when the model cannot fill the schema: subtype "success", prose in `result`)
    returns the prose instead, for the caller to classify.

    The CLI has no max_tokens flag, so `request.max_tokens` is NOT applied (it still
    keys the cache); thinking runs at CLI defaults. `input_tokens` counts fresh, cache-write
    and cache-read prompt tokens together.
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

    @property
    def version(self) -> str:
        """`claude --version`, asked afresh each time, so a run can check it did not change under it."""
        proc = subprocess.run(
            [*self._command, "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
            env=_cli_env(),
        )
        return proc.stdout.strip()

    def complete(self, request: CompletionRequest) -> Completion:
        _reject_temperature(request, self.name)
        system = request.system
        if request.system_prefix:
            system = f"{request.system_prefix}\n{_CLI_CACHE_BOUNDARY}\n{request.system}"
        args = [
            *self._command,
            "-p",
            "--safe-mode",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--model",
            request.model,
            "--output-format",
            "json",
            "--tools",
            "",
            "--system-prompt",
            system,
        ]
        if request.effort is not None:
            args += ["--effort", request.effort]
        if request.json_schema is not None:
            args += ["--json-schema", json.dumps(request.json_schema)]
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="statement-sim-") as empty_dir:
            try:
                proc = subprocess.run(
                    args,
                    input=request.prompt,
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_s,
                    check=False,
                    cwd=empty_dir,
                    env=_cli_env(),
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendError(f"claude CLI timed out after {self._timeout_s}s") from exc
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
        # The served model is the one model the CLI billed. Guessing it from the request
        # would defeat the check that rejects replies from a model we did not ask for.
        if len(parsed.model_usage) != 1:
            raise BackendError(
                f"claude CLI reported {len(parsed.model_usage)} models: {list(parsed.model_usage)}"
            )

        usage = parsed.usage
        text = parsed.result if parsed.structured_output is None else json.dumps(parsed.structured_output)
        completion = Completion(
            text=text,
            model=next(iter(parsed.model_usage)),
            stop_reason=parsed.stop_reason,
            input_tokens=usage.input_tokens
            + usage.cache_creation_input_tokens
            + usage.cache_read_input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=parsed.total_cost_usd,
            backend=self.name,
        )
        _append_usage(self._usage_log, request, completion, latency_s)
        return completion


class CachedBackend:
    """Wraps a backend with a disk cache keyed by harness version, backend name and the full request.

    A hit returns the stored Completion and makes no model call, so it is not
    written to the usage log.
    """

    def __init__(self, inner: Backend, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        self._inner = inner
        self._cache_dir = cache_dir

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def version(self) -> str:
        return self._inner.version

    def complete(self, request: CompletionRequest) -> Completion:
        identity = f"{HARNESS_VERSION}\n{self._inner.name}\n{request.model_dump_json()}"
        path = self._cache_dir / f"{hashlib.sha256(identity.encode()).hexdigest()}.json"
        if path.exists():
            return Completion.model_validate_json(path.read_text(encoding="utf-8"))
        completion = self._inner.complete(request)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        # Write then rename: an interrupted run never leaves a half-written entry that reads as a hit.
        tmp = path.with_suffix(".tmp")
        tmp.write_text(completion.model_dump_json(), encoding="utf-8")
        tmp.replace(path)
        return completion
