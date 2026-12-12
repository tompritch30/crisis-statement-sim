"""Runs one named run (arms x personas x calls, per model) and keeps every attempt.

Each run appends to `results/raw/<run>.jsonl`, one line per model call, so nothing a model
said is lost. Reading a run back judges each raw reply again and keeps one record per cell:
the last valid answer, else the last failure. A rerun skips finished cells, so an interrupted
run resumes, but only with the prompts, harness, model settings and provider version it started
with. Replies are cached on disk by harness, model settings, run, cell, attempt and prompt, so a
rerun makes no repeat calls. One `Budget` caps spend across every model of a session.
"""

import hashlib
import json
import threading
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from statement_sim import prompt as pr
from statement_sim.config import Config
from statement_sim.personas import Persona, render
from statement_sim.providers import Provider, Reply, cost, same_model

HARNESS = "v2"  # in every cache key and record: bump when the way calls are made changes


class RunSettingsError(ValueError):
    """Stored records were made with other prompts, harness, model settings or provider version."""


class BudgetExceededError(RuntimeError):
    """Spend in this session reached `--max-usd`; cells not yet started were dropped."""


class Budget:
    """Spend so far in one session, shared by every model and thread; raises once it reaches `limit`."""

    def __init__(self, limit: float | None) -> None:
        self.limit, self.spent, self._lock = limit, 0.0, threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.limit is not None and self.spent >= self.limit:
                raise BudgetExceededError(f"spent ${self.spent:.2f} of --max-usd {self.limit}")

    def charge(self, usd: float) -> None:
        with self._lock:
            self.spent += usd


@dataclass(frozen=True)
class Cell:
    model: str
    arm: str
    persona_id: int
    call: int

    @property
    def key(self) -> str:
        return f"{self.model}/{self.arm}/{self.persona_id}/{self.call}"


class Record(BaseModel):
    """One model call: one line of a run's raw JSONL. `answer`/`failure` are re-judged on load."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    run: str
    model: str
    arm: str
    persona_id: int
    call: int
    mode: str
    attempt: int
    prompt_sha256: str
    harness: str
    spec_sha256: str
    settings: dict[str, Any]
    backend_version: str
    model_served: str
    stop: str | None
    text: str  # the raw reply
    answer: pr.Answer | None
    failure: pr.Failure | None
    tokens: tuple[int, int]
    cache_read_tokens: int = 0
    cost_usd: float | None
    cached: bool


def cells(cfg: Config, run: str, model: str) -> list[Cell]:
    """The run's cells for one model, in a fixed shuffle seeded by the run name (not arm by arm),
    so a run that stops and resumes later cannot line arms up with time of day."""
    spec = cfg.runs[run]
    calls = range(spec.first_call, spec.first_call + spec.calls)
    out = [Cell(model, *x) for x in product(spec.arms, range(spec.personas), calls)]
    seed = int.from_bytes(hashlib.sha256(run.encode()).digest()[:8], "big")
    return [out[i] for i in np.random.default_rng(seed).permutation(len(out))]


def settings(cfg: Config, model: str) -> dict[str, Any]:
    """Everything about a model that can change its replies (not its prices), for records and cache keys."""
    return {"model": model, **cfg.models[model].model_dump(include={"effort", "thinking_level", "max_output_tokens"})}


def _sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prompt_for(cfg: Config, run: str, cell: Cell, personas: Sequence[Persona]) -> pr.Prompt:
    person = render(personas[cell.persona_id], cfg.runs[run].mode, cfg.personas)
    return pr.build(cfg.frame, person, cfg.arms[cell.arm], cfg.questions, cell.persona_id)


def estimate(cfg: Config, run: str, personas: Sequence[Persona]) -> dict[str, tuple[int, float]]:
    """Calls and estimated USD per model for a run: prompt characters / 4 as input tokens, each model's
    expected output tokens and prices from study.toml. Ignores retries, caching and the CLI's own context."""
    out: dict[str, tuple[int, float]] = {}
    for model in cfg.runs[run].models:
        calls, usd = 0, 0.0
        for cell in cells(cfg, run, model):
            p = prompt_for(cfg, run, cell, personas)
            tokens_in = (len(p.system) + len(p.user) + len(json.dumps(p.schema))) // 4
            usd += cost((tokens_in, cfg.models[model].output_tokens, 0, 0), cfg.models[model])
            calls += 1
        out[model] = (calls, usd)
    return out


def _judge(cfg: Config, r: Reply | Record, model: str) -> tuple[pr.Answer | None, pr.Failure | None]:
    """(answer, None) or (None, failure)."""
    ok = same_model(r.model_served, model.split(":")[1])
    verdict = pr.judge(r.text, r.stop, cfg.questions) if ok else pr.Failure.WRONG_MODEL
    return (None, verdict) if isinstance(verdict, pr.Failure) else (verdict, None)


def load(cfg: Config, path: Path) -> dict[str, Record]:
    """One record per cell key, each reply judged afresh: the last valid answer, else the last failure.
    A half-written last line (a run killed mid-write) is skipped with a warning."""
    kept: dict[str, Record] = {}
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
    for number, line in enumerate(lines, start=1):
        try:
            stored = Record.model_validate_json(line)
        except ValueError:
            if number == len(lines) and not line.endswith("\n"):
                warnings.warn(f"{path}: skipped a half-written last line", UserWarning, stacklevel=2)
                break
            raise
        answer, failure = _judge(cfg, stored, stored.model)
        record = stored.model_copy(update={"answer": answer, "failure": failure})
        held = kept.get(record.key)
        if held is None or record.answer is not None or held.answer is None:
            kept[record.key] = record
    return kept


def _cached_ask(provider: Provider, p: pr.Prompt, spec: str, salt: str, cache: Path) -> tuple[Reply, bool]:
    name = _sha256([HARNESS, spec, salt, p.sha256])
    path = cache / f"{name}.json"
    if path.exists():
        return Reply.model_validate_json(path.read_text(encoding="utf-8")), True
    reply = provider.ask(p.system, p.user, p.schema)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # write then rename: a killed run never leaves a half entry that reads as a hit
    tmp.write_text(reply.model_dump_json(), encoding="utf-8")
    tmp.replace(path)
    return reply, False


def run(
    cfg: Config,
    name: str,
    provider: Provider,
    personas: Sequence[Persona],
    *,
    cache: Path = Path("data/cache"),
    budget: Budget | None = None,
    workers: int = 4,
) -> dict[str, Record]:
    """Run every unfinished cell of `name` for `provider`; return the kept record per cell.

    A rejected reply (unparseable, invalid, or from another model) is recorded and retried once.
    Any exception cancels the cells not yet started and is re-raised; rerun to resume.
    """
    path = cfg.study.results / "raw" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    todo = cells(cfg, name, provider.id)
    prompts = {c.key: prompt_for(cfg, name, c, personas) for c in todo}
    kept = load(cfg, path)
    backend, model = provider.version, settings(cfg, provider.id)
    spec, budget, attempts = _sha256(model), budget or Budget(None), cfg.study.max_attempts
    for key, record in kept.items():
        now = (HARNESS, spec, backend)
        if key in prompts and (record.harness, record.spec_sha256, record.backend_version) != now:
            raise RunSettingsError(f"{key} was run with {record.harness}, {record.settings}, {record.backend_version}")
        if key in prompts and record.prompt_sha256 != prompts[key].sha256:
            raise RunSettingsError(f"the prompt for {key} changed since it was run; use a new run name")
    lock = threading.Lock()
    stamp: dict[str, Any] = {"run": name, "mode": cfg.runs[name].mode, "harness": HARNESS, "backend_version": backend}
    stamp |= {"spec_sha256": spec, "settings": model}

    def one(cell: Cell) -> None:
        p = prompts[cell.key]
        base: dict[str, Any] = {"key": cell.key, **vars(cell), **stamp, "prompt_sha256": p.sha256}
        first = kept[cell.key].attempt + 1 if cell.key in kept else 0  # a stopped cell resumes at its retry
        for attempt in range(first, attempts):
            budget.check()
            reply, hit = _cached_ask(provider, p, spec, f"{name}/{cell.key}/{attempt}", cache)
            answer, failure = _judge(cfg, reply, provider.id)
            record = Record(**base, attempt=attempt, **reply.model_dump(), answer=answer, failure=failure, cached=hit)
            with lock, path.open("a", encoding="utf-8") as f:
                f.write(record.model_dump_json() + "\n")
            budget.charge(0.0 if hit else reply.cost_usd or 0.0)
            if answer is not None:
                return

    done = {k for k, r in kept.items() if r.answer is not None or r.attempt + 1 >= attempts}
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for future in as_completed([pool.submit(one, c) for c in todo if c.key not in done]):
            future.result()
    finally:
        pool.shutdown(cancel_futures=True)  # after a failure, cells not yet started are dropped
    if provider.version != backend:
        raise RunSettingsError(f"{provider.id} changed version during run {name!r}: its records mix two versions")
    kept = load(cfg, path)
    return {c.key: kept[c.key] for c in todo}
