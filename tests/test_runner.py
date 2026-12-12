import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from statement_sim.llm import HARNESS_VERSION, BackendError, CachedBackend, CompletionRequest, Effort
from statement_sim.personas import Persona, load_air_fryer_households, sample_personas
from statement_sim.responses import Action, Failure
from statement_sim.runner import Cell, Record, RunSettingsError, load_results, run_cells
from statement_sim.stimulus import ARMS, NO_PERSONA, Arm, build_prompt, option_order
from tests.fakes import FakeBackend

ROWS = Path(__file__).parent / "fixtures" / "recs2024_rows.csv"
MODEL = "claude-sonnet-5-5"
ANSWER = {
    "action": Action.STOP_UNTIL_NEWS.value,
    "check_or_contact": 70,
    "trust": 5,
    "buy_again": 4,
    "reaction": "Unsettling.",
    "still_want": "Is mine one of them?",
}
VALID = json.dumps(ANSWER)


@pytest.fixture(scope="module")
def personas() -> list[Persona]:
    return sample_personas(load_air_fryer_households(ROWS), 4, np.random.default_rng(5))


def grid(personas: list[Persona], arms: tuple[Arm, ...] = ARMS[:2], call_index: int = 0) -> list[Cell]:
    return [Cell(persona=p, arm=a, call_index=call_index) for p in personas for a in arms]


def run(
    cells: list[Cell],
    backend: FakeBackend | CachedBackend,
    tmp_path: Path,
    workers: int = 2,
    model: str = MODEL,
    effort: Effort | None = None,
    free_text_first: bool = False,
    name: str = "pilot",
) -> dict[str, Record]:
    return run_cells(
        cells,
        run=name,
        model=model,
        backend=backend,
        results_dir=tmp_path,
        workers=workers,
        effort=effort,
        free_text_first=free_text_first,
    )


def raw_lines(tmp_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (tmp_path / "pilot.jsonl").read_text().splitlines()]


def test_every_cell_gets_one_call_one_raw_line_and_a_record_of_what_produced_it(
    personas: list[Persona], tmp_path: Path
) -> None:
    cells = grid(personas, call_index=1)
    fake = FakeBackend(reply=VALID)
    results = run(cells, fake, tmp_path)
    assert set(results) == {cell.key for cell in cells}
    assert len(raw_lines(tmp_path)) == len(fake.requests) == len(cells)
    for cell in cells:
        record = results[cell.key]
        assert cell.persona is not None
        assert record.answer is not None
        assert (record.run, record.arm_id, record.persona_id, record.call_index) == (
            "pilot",
            cell.arm.id,
            cell.persona.persona_id,
            1,
        )
        assert record.option_order == option_order(cell.persona.persona_id)
        assert (
            record.prompt_sha256 == build_prompt(cell.persona.text, cell.arm, cell.persona.persona_id).sha256
        )
        assert (record.harness_version, record.backend_version) == (HARNESS_VERSION, FakeBackend.version)
    assert all(r.call_index == 1 and r.attempt == 0 for r in fake.requests)


def test_a_failed_parse_is_retried_once_and_a_second_failure_is_kept_typed(
    personas: list[Persona], tmp_path: Path
) -> None:
    def first_attempt_garbled(request: CompletionRequest) -> str:
        return "Sure! I'd say" if request.attempt == 0 else VALID

    [cell] = grid(personas[:1], arms=ARMS[:1])
    assert run([cell], FakeBackend(reply=first_attempt_garbled), tmp_path)[cell.key].answer is not None
    assert [(line["attempt"], line["failure"]) for line in raw_lines(tmp_path)] == [(0, "no_json"), (1, None)]

    empty = FakeBackend(reply="")
    record = run([cell], empty, tmp_path / "again")[cell.key]
    assert (record.answer, record.failure, len(empty.requests)) == (None, Failure.EMPTY, 2)
    run([cell], empty, tmp_path / "again")  # finished after its retry: not called again
    assert len(empty.requests) == 2


@pytest.mark.parametrize(
    ("served", "stop_reason", "failure"),
    [
        ("claude-sonnet-5-5-20261201", "end_turn", None),
        ("claude-opus-5-5", "end_turn", Failure.WRONG_MODEL),
        ("claude-sonnet-5-5-mini", "end_turn", Failure.WRONG_MODEL),
        (MODEL, "refusal", Failure.REFUSED),
    ],
)
def test_replies_from_another_model_or_refused_by_the_backend_are_not_answers(
    personas: list[Persona], tmp_path: Path, served: str, stop_reason: str, failure: Failure | None
) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    fake = FakeBackend(reply=VALID, served_model=served, stop_reason=stop_reason)
    record = run([cell], fake, tmp_path)[cell.key]
    assert (record.served_model, record.failure, record.answer is None) == (
        served,
        failure,
        failure is not None,
    )


def test_a_rerun_only_calls_the_cells_not_yet_finished(personas: list[Persona], tmp_path: Path) -> None:
    run(grid(personas[:2]), FakeBackend(reply=VALID), tmp_path)
    fake = FakeBackend(reply=VALID)
    results = run(grid(personas), fake, tmp_path)
    called = {p.persona_id for p in personas if any(p.text in r.system for r in fake.requests)}
    assert called == {p.persona_id for p in personas[2:]}
    assert len(fake.requests) == len(grid(personas[2:]))
    assert len(results) == len(grid(personas))


def test_a_cell_whose_first_attempt_failed_resumes_at_the_retry(
    personas: list[Persona], tmp_path: Path
) -> None:
    cells = grid(personas[:1], arms=ARMS[:1])
    run(cells, FakeBackend(reply="not json"), tmp_path)
    path = tmp_path / "pilot.jsonl"
    path.write_text(path.read_text().splitlines(keepends=True)[0])  # stopped after attempt 0
    fake = FakeBackend(reply=VALID)
    result = run(cells, fake, tmp_path)
    assert [r.attempt for r in fake.requests] == [1]
    assert result[cells[0].key].answer is not None
    assert [line["attempt"] for line in raw_lines(tmp_path)] == [0, 1]


def _upgraded() -> FakeBackend:
    fake = FakeBackend(reply=VALID)
    fake.version = "fake 2.0"
    return fake


def _old_harness(tmp_path: Path) -> None:
    path = tmp_path / "pilot.jsonl"
    path.write_text(
        path.read_text().replace(f'"harness_version":"{HARNESS_VERSION}"', '"harness_version":"0"')
    )


@pytest.mark.parametrize(
    ("changed", "backend", "tamper"),
    [
        ({"effort": "low"}, FakeBackend, None),
        ({"free_text_first": True}, FakeBackend, None),
        ({"model": "claude-sonnet-5-5-alt"}, FakeBackend, None),
        ({}, _upgraded, None),
        ({}, FakeBackend, _old_harness),
    ],
)
def test_resuming_with_different_settings_or_versions_is_refused(
    personas: list[Persona],
    tmp_path: Path,
    changed: dict[str, Any],
    backend: Callable[[], FakeBackend],
    tamper: Callable[[Path], None] | None,
) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    if tamper:
        tamper(tmp_path)
    fake = backend()
    fake.reply = VALID
    with pytest.raises(RunSettingsError):
        run(grid(personas), fake, tmp_path, **changed)
    assert fake.requests == []


def test_resuming_after_the_prompt_changed_is_refused(personas: list[Persona], tmp_path: Path) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    reworded = personas[0].model_copy(update={"text": personas[0].text + " I work nights."})
    with pytest.raises(RunSettingsError, match="prompt"):
        run(grid([reworded]), FakeBackend(reply=VALID), tmp_path)


def test_a_backend_that_changes_version_during_a_run_fails_loudly(
    personas: list[Persona], tmp_path: Path
) -> None:
    fake = FakeBackend()

    def upgrade_midway(request: CompletionRequest) -> str:
        fake.version = "fake 2.0"
        return VALID

    fake.reply = upgrade_midway
    with pytest.raises(RunSettingsError, match="version"):
        run(grid(personas[:1]), fake, tmp_path)


def test_identical_prompts_in_two_arms_or_two_runs_are_separate_model_calls(
    personas: list[Persona], tmp_path: Path
) -> None:
    # Pilot replies informed the design, so a main run must never reuse them from the cache.
    twins = (Arm("S1", ARMS[0].statement), Arm("S1-reworded", ARMS[0].statement))
    fake = FakeBackend(reply=VALID)
    cached = CachedBackend(fake, cache_dir=tmp_path / "cache")
    for name in ("pilot", "main"):
        run(grid(personas[:1], arms=twins), cached, tmp_path, name=name)
    assert len(fake.requests) == 4
    run(grid(personas[:1], arms=twins), cached, tmp_path / "again", name="main")
    assert len(fake.requests) == 4


def append(tmp_path: Path, *lines: str) -> None:
    with (tmp_path / "pilot.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(lines))


def test_loading_judges_each_raw_reply_afresh_and_keeps_the_last_valid_one(
    personas: list[Persona], tmp_path: Path
) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    first = run([cell], FakeBackend(reply=VALID), tmp_path)[cell.key]
    later_valid = first.model_copy(update={"raw_text": json.dumps({**ANSWER, "trust": 9})})
    later_failure = first.model_copy(update={"raw_text": "{"})
    append(tmp_path, later_valid.model_dump_json() + "\n", later_failure.model_dump_json() + "\n")
    kept = load_results(tmp_path / "pilot.jsonl")[cell.key]
    assert kept.answer is not None
    assert kept.answer.trust == 9

    # The stored verdict is ignored: a reply that is not an answer is a failure, whatever the line says.
    tampered = first.model_copy(update={"raw_text": "I'd rather not say."})
    (tmp_path / "pilot.jsonl").write_text(tampered.model_dump_json() + "\n", encoding="utf-8")
    kept = load_results(tmp_path / "pilot.jsonl")[cell.key]
    assert (kept.answer, kept.failure) == (None, Failure.NO_JSON)


def test_a_half_written_last_line_is_skipped_but_a_corrupt_earlier_line_is_an_error(
    personas: list[Persona], tmp_path: Path
) -> None:
    cells = grid(personas[:1])
    run(cells, FakeBackend(reply=VALID), tmp_path)
    path = tmp_path / "pilot.jsonl"
    lines = path.read_text(encoding="utf-8")
    append(tmp_path, '{"key": "S1/0/0", "run": "pi')
    with pytest.warns(UserWarning, match="half-written"):
        assert set(load_results(path)) == {cell.key for cell in cells}
    path.write_text('{"key": "S1/0/0"}\n' + lines, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_results(path)


def test_parallel_workers_write_whole_lines(personas: list[Persona], tmp_path: Path) -> None:
    cells = [Cell(p, a, call_index=i) for p in personas for a in ARMS for i in range(3)]
    run(cells, FakeBackend(reply=VALID), tmp_path, workers=8)
    assert len(raw_lines(tmp_path)) == len(cells)


def test_a_failed_call_stops_the_run_before_the_remaining_cells(
    personas: list[Persona], tmp_path: Path
) -> None:
    def broken(request: CompletionRequest) -> str:
        raise BackendError("claude CLI timed out after 600s")

    fake = FakeBackend(reply=broken)
    cells = grid(personas, arms=ARMS)
    with pytest.raises(BackendError, match="timed out"):
        run(cells, fake, tmp_path, workers=1)
    assert len(fake.requests) < len(cells)


def test_no_persona_cells_hold_no_survey_fields_and_alternate_option_order(tmp_path: Path) -> None:
    system = Cell(persona=None, arm=ARMS[0]).prompt(free_text_first=True).system
    # The fields a persona text is built from (personas.persona_text), none of which may appear here.
    for field in ("income", "education", "race", "Hispanic", "rent", "household", "confidence", "region"):
        assert field.lower() not in system.lower()
    assert NO_PERSONA in system
    assert not any(ch.isdigit() for ch in system)

    cells = [Cell(persona=None, arm=ARMS[0], call_index=i) for i in range(4)]
    fake = FakeBackend(reply=VALID)
    results = run(cells, CachedBackend(fake, cache_dir=tmp_path / "cache"), tmp_path)
    assert len(fake.requests) == len(results) == 4
    orders = [results[cell.key].option_order for cell in cells]
    assert orders[0] == orders[2] == tuple(Action)
    assert orders[1] == orders[3] == tuple(Action)[::-1]
    assert all(record.persona_id is None for record in results.values())
