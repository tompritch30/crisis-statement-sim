"""Run one named study run: arms x personas x call indices through the cached Claude CLI.

Runs are data (`RUNS`), so every run the study makes is listed in one place with
its exact settings. Each writes `results/raw/<run>.jsonl` through the runner, which
resumes an interrupted run and refuses to resume with changed settings.

Usage: uv run python scripts/run_study.py <run-name>   (after `make personas`)
"""

import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from statement_sim.llm import DEFAULT_USAGE_LOG, CachedBackend, ClaudeCliBackend, Effort
from statement_sim.personas import Persona
from statement_sim.runner import Cell, run_cells
from statement_sim.stimulus import ARMS, RECALL_ARMS

PERSONAS = Path("data/personas.jsonl")
RESULTS = Path("results/raw")
WORKERS = 4


@dataclass(frozen=True)
class RunSpec:
    arm_ids: tuple[str, ...]
    persona_ids: tuple[int, ...]
    call_indices: tuple[int, ...]
    model: str
    effort: Effort
    free_text_first: bool


# Effort "low": Anthropic's Sonnet 5.5 guide says to start chat-like work at low or
# medium, and a gut reaction is not an accuracy task (see docs/AGENT-LOG.md).
_PILOT = RunSpec(
    arm_ids=("C0", "N", "S4"),
    persona_ids=tuple(range(10)),
    call_indices=(0,),
    model="claude-sonnet-5-5",
    effort="low",
    free_text_first=False,
)
RUNS: dict[str, RunSpec] = {
    "pilot-structured-first": _PILOT,
    "pilot-free-text-first": replace(_PILOT, free_text_first=True),
}


def cells(spec: RunSpec, personas: list[Persona]) -> list[Cell]:
    arms = {arm.id: arm for arm in (*ARMS, *RECALL_ARMS)}
    by_id = {p.persona_id: p for p in personas}
    return [
        Cell(persona=by_id[pid], arm=arms[arm_id], call_index=call)
        for arm_id in spec.arm_ids
        for pid in spec.persona_ids
        for call in spec.call_indices
    ]


def _usage_lines(path: Path = DEFAULT_USAGE_LOG) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in RUNS:
        print(f"usage: run_study.py <run-name>; runs: {', '.join(RUNS)}", file=sys.stderr)
        return 2
    name = sys.argv[1]
    spec = RUNS[name]
    lines = PERSONAS.read_text(encoding="utf-8").splitlines()
    personas = [Persona.model_validate_json(line) for line in lines]
    todo = cells(spec, personas)
    before = len(_usage_lines())
    started = time.monotonic()
    kept = run_cells(
        todo,
        run=name,
        model=spec.model,
        backend=CachedBackend(ClaudeCliBackend()),
        results_dir=RESULTS,
        effort=spec.effort,
        free_text_first=spec.free_text_first,
        workers=WORKERS,
    )
    minutes = (time.monotonic() - started) / 60
    # Real calls only: cache hits are not in the usage log.
    new = [json.loads(line) for line in _usage_lines()[before:]]
    cost = sum(line["cost_usd"] or 0.0 for line in new)
    failed = [r for r in kept.values() if r.answer is None]
    print(f"run {name}: {len(todo)} cells, {len(new)} real model calls in {minutes:.2f} min", file=sys.stderr)
    if new and minutes > 0:
        print(f"  {len(new) / minutes:.1f} calls/min, cost ${cost:.4f} (CLI-reported)", file=sys.stderr)
    print(f"  cells without a valid answer: {len(failed)}", file=sys.stderr)
    for record in failed:
        print(f"    {record.key}: {record.failure}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
