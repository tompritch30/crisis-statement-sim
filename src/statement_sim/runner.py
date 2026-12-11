"""Runs study cells (persona x arm x call) through a backend and keeps every attempt.

Each run appends to `results/raw/<run>.jsonl`, one line per model call, so nothing
a model said is ever lost or overwritten. Reading a run back judges each raw reply
again and keeps one record per cell: the last valid answer, or the last failure if
there was none. A rerun skips finished cells, so an interrupted run resumes where it
stopped, but only with the settings and prompts it started with.
"""

import threading
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from statement_sim.llm import HARNESS_VERSION, Backend, CompletionRequest, Effort, is_requested_model
from statement_sim.personas import Persona
from statement_sim.responses import Action, Answer, Failure, Parsed, parse_reply
from statement_sim.stimulus import NO_PERSONA, Arm, Prompt, build_prompt

MAX_ATTEMPTS = 2  # the first try plus one retry on a rejected reply
# Applied by the API backend only (the CLI has no flag); generous because thinking counts against it.
MAX_TOKENS = 4096


class RunSettingsError(ValueError):
    """A run's stored records were made with other settings or prompts than this call's."""


@dataclass(frozen=True)
class Cell:
    """One call of the study design. `persona=None` is the no-persona baseline: its calls
    differ only by `call_index`, and their option order alternates by call instead of persona."""

    persona: Persona | None
    arm: Arm
    call_index: int = 0

    @property
    def persona_id(self) -> int | None:
        return None if self.persona is None else self.persona.persona_id

    @property
    def key(self) -> str:
        who = "none" if self.persona is None else self.persona.persona_id
        return f"{self.arm.id}/{who}/{self.call_index}"

    def prompt(self, free_text_first: bool) -> Prompt:
        if self.persona is None:
            return build_prompt(NO_PERSONA, self.arm, self.call_index, free_text_first)
        return build_prompt(self.persona.text, self.arm, self.persona.persona_id, free_text_first)


class Record(BaseModel):
    """One model call: one line of a run's raw JSONL.

    `answer`, `failure` and `fenced` are the verdict at write time, kept for people
    reading the file; `load_results` recomputes them from `raw_text`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    run: str
    arm_id: str
    persona_id: int | None  # None for the no-persona baseline
    call_index: int
    attempt: int
    option_order: tuple[Action, ...]
    free_text_first: bool
    prompt_sha256: str
    requested_model: str
    effort: Effort | None
    harness_version: str
    backend_version: str
    served_model: str
    stop_reason: str | None
    raw_text: str
    fenced: bool
    answer: Answer | None
    failure: Failure | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None

    @property
    def finished(self) -> bool:
        return self.answer is not None or self.attempt + 1 >= MAX_ATTEMPTS


def _judge(raw_text: str, stop_reason: str | None, served_model: str, requested_model: str) -> Parsed:
    if not is_requested_model(served_model, requested_model):
        return Parsed(answer=None, failure=Failure.WRONG_MODEL, fenced=False)
    return parse_reply(raw_text, stop_reason)


def load_results(path: Path) -> dict[str, Record]:
    """One record per cell key, each reply judged afresh: the last valid answer, else the last failure.

    A half-written last line (a run killed mid-write) is skipped with a warning; a
    malformed line anywhere else is an error.
    """
    kept: dict[str, Record] = {}
    if not path.exists():
        return kept
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    for number, line in enumerate(lines, start=1):
        try:
            stored = Record.model_validate_json(line)
        except ValidationError:
            if number == len(lines) and not line.endswith("\n"):
                warnings.warn(f"{path}: skipped a half-written last line", UserWarning, stacklevel=2)
                break
            raise
        parsed = _judge(stored.raw_text, stored.stop_reason, stored.served_model, stored.requested_model)
        record = stored.model_copy(
            update={"answer": parsed.answer, "failure": parsed.failure, "fenced": parsed.fenced}
        )
        held = kept.get(record.key)
        if held is None or record.answer is not None or held.answer is None:
            kept[record.key] = record
    return kept


def _check_resume(
    kept: dict[str, Record],
    prompts: dict[str, Prompt],
    settings: tuple[str, Effort | None, bool, str, str],
) -> None:
    for record in kept.values():
        stored = (
            record.requested_model,
            record.effort,
            record.free_text_first,
            record.harness_version,
            record.backend_version,
        )
        if stored != settings:
            raise RunSettingsError(
                f"run {record.run!r} was made with (model, effort, free_text_first, harness version, "
                f"backend version) = {stored}, not {settings}; start a new run name instead"
            )
    for key, prompt in prompts.items():
        if key in kept and kept[key].prompt_sha256 != prompt.sha256:
            raise RunSettingsError(
                f"the prompt for cell {key} changed since it was run; start a new run name"
            )


def run_cells(
    cells: Sequence[Cell],
    *,
    run: str,
    model: str,
    backend: Backend,
    results_dir: Path,
    effort: Effort | None = None,
    free_text_first: bool = False,
    workers: int = 4,
) -> dict[str, Record]:
    """Run every unfinished cell, `workers` at a time; return the kept record for each of `cells`.

    A reply that fails to parse, or comes from a model other than `model`, is recorded
    and retried once. Any exception (a failed or timed-out call) cancels the cells not
    yet started and is re-raised; rerun to resume. Resuming with a different model,
    effort, question order, prompt, harness or backend version raises RunSettingsError,
    and so does a backend whose version changed during the run.
    """
    path = results_dir / f"{run}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    prompts = {cell.key: cell.prompt(free_text_first) for cell in cells}
    kept = load_results(path)
    backend_version = backend.version
    _check_resume(kept, prompts, (model, effort, free_text_first, HARNESS_VERSION, backend_version))
    done = {key for key, record in kept.items() if record.finished}
    lock = threading.Lock()

    def run_cell(cell: Cell) -> None:
        prompt = prompts[cell.key]
        # A cell stopped after a failed attempt resumes at its retry, not at a second first try.
        first = kept[cell.key].attempt + 1 if cell.key in kept else 0
        for attempt in range(first, MAX_ATTEMPTS):
            completion = backend.complete(
                CompletionRequest(
                    model=model,
                    system_prefix=prompt.system_prefix,
                    system=prompt.system,
                    prompt=prompt.user,
                    max_tokens=MAX_TOKENS,
                    effort=effort,
                    json_schema=prompt.schema,
                    run=run,
                    arm_id=cell.arm.id,
                    call_index=cell.call_index,
                    attempt=attempt,
                )
            )
            parsed = _judge(completion.text, completion.stop_reason, completion.model, model)
            record = Record(
                key=cell.key,
                run=run,
                arm_id=cell.arm.id,
                persona_id=cell.persona_id,
                call_index=cell.call_index,
                attempt=attempt,
                option_order=prompt.option_order,
                free_text_first=free_text_first,
                prompt_sha256=prompt.sha256,
                requested_model=model,
                effort=effort,
                harness_version=HARNESS_VERSION,
                backend_version=backend_version,
                served_model=completion.model,
                stop_reason=completion.stop_reason,
                raw_text=completion.text,
                fenced=parsed.fenced,
                answer=parsed.answer,
                failure=parsed.failure,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
                cost_usd=completion.cost_usd,
            )
            with lock, path.open("a", encoding="utf-8") as f:
                f.write(record.model_dump_json() + "\n")
            if record.answer is not None:
                return

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(run_cell, cell) for cell in cells if cell.key not in done]
        for future in as_completed(futures):
            future.result()
    finally:
        # On a failure, cells not yet started are dropped rather than run against a broken backend.
        pool.shutdown(cancel_futures=True)

    if backend.version != backend_version:
        raise RunSettingsError(
            f"the backend changed version during run {run!r} ({backend_version!r} -> {backend.version!r}); "
            "its records mix two versions"
        )
    kept = load_results(path)
    return {cell.key: kept[cell.key] for cell in cells}
