"""The independent check on the needs codebook (DECISIONS row 16): the same model coder on two
seeded samples. `needs-check`: 60 `main` answers (the codebook was tuned on main, so this is
in-sample). `needs-check-holdout`: 20 S4 and 20 S5 answers from `fifth-statement`, which the
codebook never saw (out of sample). Each writes `results/raw/<run>.jsonl`; `make results`
compares the labels with the codebook's. This script makes the calls and nothing else.

Usage: uv run python -m scripts.check_needs {needs-check|needs-check-holdout}
"""

import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from statement_sim.llm import DEFAULT_USAGE_LOG, Backend, CachedBackend, ClaudeCliBackend, is_requested_model
from statement_sim.needs import ModelCoding, coding_request, load_codings, parse_coding, sample_keys
from statement_sim.runner import Record, load_results

RAW = Path("results/raw")
RUN = "needs-check"
HOLDOUT_RUN = "needs-check-holdout"
MODEL = "claude-sonnet-5-5"
SAMPLE = 60
HOLDOUT_PER_ARM = 20
SEED = (20261211, 16)  # 16: DECISIONS row 16
HOLDOUT_SEED = (20261211, 16, 1)


def code_sample(
    records: Mapping[str, Record],
    backend: Backend,
    out: Path,
    n: int,
    rng: np.random.Generator,
    run: str = RUN,
) -> list[ModelCoding]:
    """Model-code a seeded sample of `n` valid answers; keys already in `out` are not asked again."""
    valid = {key: (r.arm_id, r.answer.still_want) for key, r in records.items() if r.answer is not None}
    done = load_codings(out)
    for key in sample_keys(valid, n, rng):
        if key in done:
            continue
        arm_id, text = valid[key]
        completion = backend.complete(coding_request(text, model=MODEL, effort="low", run=run, arm_id=arm_id))
        labels = parse_coding(completion.text) if is_requested_model(completion.model, MODEL) else None
        coding = ModelCoding(
            key=key,
            still_want=text,
            requested_model=MODEL,
            served_model=completion.model,
            stop_reason=completion.stop_reason,
            raw_text=completion.text,
            labels=labels,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            cost_usd=completion.cost_usd,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as f:
            f.write(coding.model_dump_json() + "\n")
        done[key] = coding
    return list(done.values())


def code_holdout(
    records: Mapping[str, Record], backend: Backend, out: Path, per_arm: int, rng: np.random.Generator
) -> list[ModelCoding]:
    """`per_arm` answers from each of S4 and S5, drawn from one seeded stream."""
    codings: list[ModelCoding] = []
    for arm in ("S4", "S5"):
        on_arm = {key: r for key, r in records.items() if r.arm_id == arm}
        codings = code_sample(on_arm, backend, out, per_arm, rng, HOLDOUT_RUN)
    return codings


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in (RUN, HOLDOUT_RUN):
        print(f"usage: check_needs.py {{{RUN}|{HOLDOUT_RUN}}}", file=sys.stderr)
        return 2
    run = sys.argv[1]
    usage_before = (
        DEFAULT_USAGE_LOG.read_text(encoding="utf-8").count("\n") if DEFAULT_USAGE_LOG.exists() else 0
    )
    started = time.monotonic()
    backend = CachedBackend(ClaudeCliBackend())
    out = RAW / f"{run}.jsonl"
    if run == RUN:
        main_records = load_results(RAW / "main.jsonl")
        codings = code_sample(main_records, backend, out, SAMPLE, np.random.default_rng(SEED))
    else:
        fifth = load_results(RAW / "fifth-statement.jsonl")
        codings = code_holdout(fifth, backend, out, HOLDOUT_PER_ARM, np.random.default_rng(HOLDOUT_SEED))
    lines = DEFAULT_USAGE_LOG.read_text(encoding="utf-8").splitlines() if DEFAULT_USAGE_LOG.exists() else []
    new = [json.loads(line) for line in lines[usage_before:]]
    cost = sum(line["cost_usd"] or 0.0 for line in new)
    minutes = (time.monotonic() - started) / 60
    failed = [c.key for c in codings if c.labels is None]
    print(
        f"run {run}: {len(codings)} answers coded, {len(new)} real model calls in {minutes:.2f} min",
        file=sys.stderr,
    )
    print(
        f"  cost ${cost:.4f} (CLI-reported); codings without valid labels: {len(failed)} {failed}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
