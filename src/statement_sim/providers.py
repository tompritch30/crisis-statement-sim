"""The model boundary: `ask(system, user, schema) -> Reply`, one adapter per provider.

Each adapter uses its provider's native structured output and leaves sampling at the
provider's default (no temperature: current Claude models reject it, and the CLI has no
flag). API keys come only from the environment, read when the provider is made; they are
never stored on our objects, written to the cache or raw records, or shown in reprs or
errors (SDK errors are re-raised scrubbed and unchained).
"""

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from importlib.metadata import version as package_version
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from statement_sim.config import Model
from statement_sim.leaks import SECRETS
from statement_sim.prompt import BOUNDARY

KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
# Kept out of the CLI's environment so it bills the logged-in plan, never an API key.
_CLI_DROPS = {*KEY_VARS.values(), "GOOGLE_API_KEY"}
# Provider errors that mean the prompt did not fit; recorded as a failure, not raised.
_CONTEXT = re.compile(r"context_length_exceeded|prompt is too long|exceeds the maximum number of tokens", re.I)


class Reply(BaseModel):
    """One model reply. `stop` is one of `prompt.judge`'s named reasons or the provider's own."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    model_served: str
    cost_usd: float | None
    tokens: tuple[int, int]  # input, output
    stop: str | None = None
    cache_read_tokens: int = 0  # input tokens read from the provider's prompt cache, part of tokens[0]


class Provider(Protocol):
    id: str

    @property
    def version(self) -> str: ...

    def ask(self, system: str, user: str, schema: dict[str, Any]) -> Reply: ...


class ProviderError(RuntimeError):
    """A call failed; the message is scrubbed of keys."""


class MissingKeyError(LookupError):
    """The provider's API key is not set; the run skips this model."""


def same_model(served: str, requested: str) -> bool:
    """The requested id, or a dated snapshot of it (`-YYYYMMDD` or `-YYYY-MM-DD`)."""
    served = served.removeprefix("models/")
    return re.fullmatch(re.escape(requested) + r"(-\d{8}|-\d{4}-\d{2}-\d{2})?", served) is not None


def cost(tokens: tuple[int, int, int, int], spec: Model) -> float:
    """USD for (input, output, cache write, cache read) tokens; cache tokens at input price if unpriced."""
    write, read = spec.cache_usd_per_mtok or (spec.usd_per_mtok[0],) * 2
    return sum(t * p for t, p in zip(tokens, (*spec.usd_per_mtok, write, read), strict=True)) / 1e6


def scrub(text: str) -> str:
    for var in KEY_VARS.values():
        if os.environ.get(var):
            text = text.replace(os.environ[var], "[key]")
    for pattern in SECRETS.values():
        text = pattern.sub("[redacted]", text)
    return text


def strip_bounds(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema without numeric and length bounds, which some structured-output APIs reject.
    The question text states the range and `prompt.check` still enforces it."""
    bounds = {"minimum", "maximum", "minLength", "maxLength"}
    props = {k: {f: v for f, v in p.items() if f not in bounds} for k, p in schema["properties"].items()}
    return {**schema, "properties": props}


_SUBPROCESS: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 600, "check": False}


class ClaudeCli:
    """A logged-in Claude Code CLI, headless (`claude -p`), with v1's isolation (DECISIONS row 8):
    our system prompt replaces Claude Code's, `--safe-mode` keeps local CLAUDE.md, memory, skills
    and hooks out, no tools, and each call runs in a fresh empty folder. The CLI still adds an
    environment block and an account reminder. The served model is the one model the CLI billed.
    """

    def __init__(self, model: str, spec: Model, run: Callable[..., Any] = subprocess.run) -> None:
        self.id, self._model, self._effort, self._run = f"claude-cli:{model}", model, spec.effort, run

    def __repr__(self) -> str:
        return f"ClaudeCli({self._model!r})"

    def _exec(self, args: list[str], stdin: str = "", cwd: str | None = None) -> Any:
        env = {k: v for k, v in os.environ.items() if k not in _CLI_DROPS}
        env["DISABLE_AUTOUPDATER"] = "1"  # one CLI version for the whole run
        try:
            return self._run(["claude", *args], input=stdin, cwd=cwd, env=env, **_SUBPROCESS)
        except subprocess.TimeoutExpired as exc:
            raise ProviderError("claude CLI timed out") from exc

    @property
    def version(self) -> str:
        return str(self._exec(["--version"]).stdout.strip())

    def ask(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        args = ["-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
        args += ["--model", self._model, "--tools", "", "--system-prompt", system, "--json-schema", json.dumps(schema)]
        if self._effort:
            args += ["--effort", self._effort]
        with tempfile.TemporaryDirectory(prefix="statement-sim-") as empty:
            proc = self._exec(args, user, empty)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            raise ProviderError(f"claude CLI exited {proc.returncode}, no JSON: {scrub(proc.stderr)[:300]}") from None
        if proc.returncode != 0 or out.get("is_error"):
            raise ProviderError(f"claude CLI exited {proc.returncode}: {scrub(str(out.get('result')))[:300]}")
        models = list(out.get("modelUsage", {}))
        if len(models) != 1:
            raise ProviderError(f"claude CLI reported {len(models)} models: {models}")
        usage, parsed = out.get("usage", {}), out.get("structured_output")
        tokens_in = sum(usage.get(f"{k}input_tokens", 0) for k in ("", "cache_creation_", "cache_read_"))
        text = out.get("result", "") if parsed is None else json.dumps(parsed)
        tokens, cost_usd = (tokens_in, usage.get("output_tokens", 0)), out.get("total_cost_usd")
        cached = usage.get("cache_read_input_tokens", 0)
        return Reply(
            text=text,
            model_served=models[0],
            cost_usd=cost_usd,
            tokens=tokens,
            stop=out.get("stop_reason"),
            cache_read_tokens=cached,
        )


_Tokens = tuple[int, int, int, int]


class _Api:
    """Shared by the SDK adapters: the provider id, prices, the SDK client and scrubbed errors."""

    sdk = ""

    def __init__(self, model: str, spec: Model, client: Any) -> None:
        self.id, self._model, self._spec, self._client = f"{type(self).__name__.lower()}:{model}", model, spec, client

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._model!r})"

    @property
    def version(self) -> str:
        return f"{self.sdk} {package_version(self.sdk)}"

    def ask(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        system = system.replace(f"\n{BOUNDARY}\n", "\n")  # the marker is for the CLI only (prompt.BOUNDARY)
        try:
            text, served, tokens, stop = self._call(system, user, strip_bounds(schema))
        except Exception as exc:  # noqa: BLE001 - any SDK error may echo request details: re-raise scrubbed, unchained
            if _CONTEXT.search(str(exc)):
                return Reply(text="", model_served=self._model, cost_usd=0.0, tokens=(0, 0), stop="context_exceeded")
            raise ProviderError(scrub(f"{self.id}: {type(exc).__name__}: {exc}")[:500]) from None
        tokens_in = tokens[0] + tokens[2] + tokens[3]
        return Reply(
            text=text,
            model_served=served,
            cost_usd=cost(tokens, self._spec),
            tokens=(tokens_in, tokens[1]),
            stop=stop,
            cache_read_tokens=tokens[3],
        )

    def _call(self, system: str, user: str, schema: dict[str, Any]) -> tuple[str, str, _Tokens, str | None]:
        """Text, served model, (input, output, cache write, cache read) tokens and stop reason."""
        raise NotImplementedError


class Anthropic(_Api):
    sdk = "anthropic"

    def _call(self, system: str, user: str, schema: dict[str, Any]) -> tuple[str, str, _Tokens, str | None]:
        output: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self._spec.effort:
            output["effort"] = self._spec.effort
        extra = {"max_tokens": self._spec.max_output_tokens, "messages": [{"role": "user", "content": user}]}
        r = self._client.messages.create(model=self._model, system=system, output_config=output, **extra)
        u = r.usage
        tokens = (u.input_tokens, u.output_tokens, u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0)
        stop = "context_exceeded" if r.stop_reason == "model_context_window_exceeded" else r.stop_reason
        return "".join(b.text for b in r.content if b.type == "text"), r.model, tokens, stop


class OpenAI(_Api):
    sdk = "openai"

    def _call(self, system: str, user: str, schema: dict[str, Any]) -> tuple[str, str, _Tokens, str | None]:
        fmt = {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}
        extra: dict[str, Any] = {"max_output_tokens": self._spec.max_output_tokens, "text": {"format": fmt}}
        if self._spec.effort:
            extra["reasoning"] = {"effort": self._spec.effort}
        r = self._client.responses.create(model=self._model, instructions=system, input=user, **extra)
        refused = any(getattr(c, "type", "") == "refusal" for o in r.output for c in getattr(o, "content", None) or [])
        cut = r.status == "incomplete" and getattr(r.incomplete_details, "reason", "") == "max_output_tokens"
        stop = "refusal" if refused else "max_tokens" if cut else r.status
        cached = getattr(getattr(r.usage, "input_tokens_details", None), "cached_tokens", 0) or 0  # in input_tokens
        return r.output_text, r.model, (r.usage.input_tokens - cached, r.usage.output_tokens, 0, cached), stop


class Gemini(_Api):
    sdk = "google-genai"

    def _call(self, system: str, user: str, schema: dict[str, Any]) -> tuple[str, str, _Tokens, str | None]:
        config: dict[str, Any] = {"system_instruction": system, "response_mime_type": "application/json"}
        config |= {"response_json_schema": schema, "max_output_tokens": self._spec.max_output_tokens}
        if self._spec.thinking_level is not None:
            config["thinking_config"] = {"thinking_level": self._spec.thinking_level}
        r = self._client.models.generate_content(model=self._model, contents=user, config=config)
        u = r.usage_metadata
        finish = str(getattr(r.candidates[0], "finish_reason", "")) if r.candidates else ""
        if getattr(r.prompt_feedback, "block_reason", None) or not r.candidates:
            stop: str | None = "blocked"  # the prompt was blocked, or no candidate came back
        elif "MAX_TOKENS" in finish:
            stop = "max_tokens"
        else:
            stop = "refusal" if "SAFETY" in finish or "PROHIBITED" in finish else finish
        tokens_out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)  # thinking is billed as output
        text = (r.text or "") if r.candidates else ""
        cached = getattr(u, "cached_content_token_count", 0) or 0  # included in prompt_token_count
        return text, r.model_version or "", ((u.prompt_token_count or 0) - cached, tokens_out, 0, cached), stop


def make(model_id: str, spec: Model) -> Provider:
    """The adapter for `provider:model`. Raises MissingKeyError if its API key is not in the environment."""
    provider, model = model_id.split(":")
    if provider == "claude-cli":
        return ClaudeCli(model, spec)
    if provider not in KEY_VARS:
        raise ValueError(f"unknown provider {provider!r}")
    if not (key := os.environ.get(KEY_VARS[provider])):
        raise MissingKeyError(f"{KEY_VARS[provider]} is not set: skipping {model_id}")
    # Official SDKs only, imported here so the core install does not need them (`uv sync --extra providers`).
    if provider == "anthropic":
        import anthropic

        return Anthropic(model, spec, anthropic.Anthropic(api_key=key))
    if provider == "openai":
        import openai

        return OpenAI(model, spec, openai.OpenAI(api_key=key))
    from google import genai

    return Gemini(model, spec, genai.Client(api_key=key))
