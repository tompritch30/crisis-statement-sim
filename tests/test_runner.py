import json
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
) -> dict[str, Record]:
    return run_cells(
        cells,
        run="pilot",
        model=model,
        backend=backend,
        results_dir=tmp_path,
        workers=workers,
        effort=effort,
        free_text_first=free_text_first,
    )


def raw_lines(tmp_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (tmp_path / "pilot.jsonl").read_text().splitlines()]


def test_every_cell_gets_an_answer_and_one_raw_line(personas: list[Persona], tmp_path: Path) -> None:
    cells = grid(personas)
    results = run(cells, FakeBackend(reply=VALID), tmp_path)
    assert set(results) == {cell.key for cell in cells}
    for cell in cells:
        record = results[cell.key]
        assert cell.persona is not None
        assert record.answer is not None
        assert record.answer.stopped
        assert (record.run, record.arm_id, record.persona_id) == (
            "pilot",
            cell.arm.id,
            cell.persona.persona_id,
        )
        assert record.option_order == option_order(cell.persona.persona_id)
        assert (record.requested_model, record.served_model) == (MODEL, MODEL)
    assert len(raw_lines(tmp_path)) == len(cells)


def test_each_record_says_which_prompt_harness_and_backend_produced_it(
    personas: list[Persona], tmp_path: Path
) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    record = run([cell], FakeBackend(reply=VALID), tmp_path)[cell.key]
    assert cell.persona is not None
    assert record.prompt_sha256 == build_prompt(cell.persona.text, cell.arm, cell.persona.persona_id).sha256
    assert (record.harness_version, record.backend_version) == (HARNESS_VERSION, FakeBackend.version)
    assert record.stop_reason == "end_turn"


def test_each_request_carries_its_cell_and_the_persona_as_system_prompt(
    personas: list[Persona], tmp_path: Path
) -> None:
    fake = FakeBackend(reply=VALID)
    run(grid(personas[:1], call_index=1), fake, tmp_path)
    assert sorted((r.arm_id, r.call_index, r.attempt) for r in fake.requests) == [("S1", 1, 0), ("S2", 1, 0)]
    assert all(personas[0].text in r.system for r in fake.requests)


def test_a_failed_parse_is_retried_once(personas: list[Persona], tmp_path: Path) -> None:
    def first_attempt_garbled(request: CompletionRequest) -> str:
        return "Sure! I'd say" if request.attempt == 0 else VALID

    [cell] = grid(personas[:1], arms=ARMS[:1])
    results = run([cell], FakeBackend(reply=first_attempt_garbled), tmp_path)
    assert results[cell.key].answer is not None
    assert [(line["attempt"], line["failure"]) for line in raw_lines(tmp_path)] == [(0, "no_json"), (1, None)]


def test_a_cell_that_fails_twice_is_kept_as_a_typed_failure(personas: list[Persona], tmp_path: Path) -> None:
    fake = FakeBackend(reply="")
    [cell] = grid(personas[:1], arms=ARMS[:1])
    results = run([cell], fake, tmp_path)
    assert (results[cell.key].answer, results[cell.key].failure) == (None, Failure.EMPTY)
    assert len(fake.requests) == 2
    run([cell], fake, tmp_path)
    assert len(fake.requests) == 2


def test_a_refusal_reported_by_the_backend_is_a_refusal(personas: list[Persona], tmp_path: Path) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    record = run([cell], FakeBackend(reply=VALID, stop_reason="refusal"), tmp_path)[cell.key]
    assert (record.answer, record.failure) == (None, Failure.REFUSED)


@pytest.mark.parametrize(
    ("served", "accepted"),
    [("claude-sonnet-5-5-20261201", True), ("claude-opus-5-5", False), ("claude-sonnet-5-5-mini", False)],
)
def test_replies_from_a_model_that_was_not_requested_are_rejected(
    personas: list[Persona], tmp_path: Path, served: str, accepted: bool
) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    record = run([cell], FakeBackend(reply=VALID, served_model=served), tmp_path)[cell.key]
    assert record.served_model == served
    assert (record.answer is not None) is accepted
    assert record.failure == (None if accepted else Failure.WRONG_MODEL)


def test_a_rerun_only_calls_the_cells_not_yet_finished(personas: list[Persona], tmp_path: Path) -> None:
    run(grid(personas[:2]), FakeBackend(reply=VALID), tmp_path)
    fake = FakeBackend(reply=VALID)
    results = run(grid(personas), fake, tmp_path)
    called = {p.persona_id for p in personas if any(p.text in r.system for r in fake.requests)}
    assert called == {p.persona_id for p in personas[2:]}
    assert len(fake.requests) == len(grid(personas[2:]))
    assert len(results) == len(grid(personas))


@pytest.mark.parametrize(
    "changed", [{"effort": "low"}, {"free_text_first": True}, {"model": "claude-sonnet-5-5-alt"}]
)
def test_resuming_with_different_settings_is_refused(
    personas: list[Persona], tmp_path: Path, changed: dict[str, Any]
) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    fake = FakeBackend(reply=VALID)
    with pytest.raises(RunSettingsError):
        run(grid(personas), fake, tmp_path, **changed)
    assert fake.requests == []


def test_resuming_after_the_prompt_changed_is_refused(personas: list[Persona], tmp_path: Path) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    reworded = personas[0].model_copy(update={"text": personas[0].text + " I work nights."})
    with pytest.raises(RunSettingsError, match="prompt"):
        run(grid([reworded]), FakeBackend(reply=VALID), tmp_path)


def test_identical_prompts_in_two_arms_are_separate_model_calls(
    personas: list[Persona], tmp_path: Path
) -> None:
    twins = (Arm("S1", ARMS[0].statement), Arm("S1-reworded", ARMS[0].statement))
    fake = FakeBackend(reply=VALID)
    run(grid(personas[:1], arms=twins), CachedBackend(fake, cache_dir=tmp_path / "cache"), tmp_path)
    assert len(fake.requests) == 2


def append(tmp_path: Path, *lines: str) -> None:
    with (tmp_path / "pilot.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(lines))


def test_loading_keeps_the_last_valid_reply_per_cell(personas: list[Persona], tmp_path: Path) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    first = run([cell], FakeBackend(reply=VALID), tmp_path)[cell.key]
    later_valid = first.model_copy(update={"raw_text": json.dumps({**ANSWER, "trust": 9})})
    later_failure = first.model_copy(update={"raw_text": "{"})
    append(tmp_path, later_valid.model_dump_json() + "\n", later_failure.model_dump_json() + "\n")
    kept = load_results(tmp_path / "pilot.jsonl")[cell.key]
    assert kept.answer is not None
    assert kept.answer.trust == 9


def test_loading_judges_the_raw_reply_not_the_stored_verdict(personas: list[Persona], tmp_path: Path) -> None:
    [cell] = grid(personas[:1], arms=ARMS[:1])
    tampered = run([cell], FakeBackend(reply=VALID), tmp_path)[cell.key].model_copy(
        update={"raw_text": "I'd rather not say."}
    )
    (tmp_path / "pilot.jsonl").write_text(tampered.model_dump_json() + "\n", encoding="utf-8")
    kept = load_results(tmp_path / "pilot.jsonl")[cell.key]
    assert (kept.answer, kept.failure) == (None, Failure.NO_JSON)


def test_a_half_written_last_line_is_skipped_with_a_warning(personas: list[Persona], tmp_path: Path) -> None:
    cells = grid(personas[:1])
    run(cells, FakeBackend(reply=VALID), tmp_path)
    append(tmp_path, '{"key": "S1/0/0", "run": "pi')
    with pytest.warns(UserWarning, match="half-written"):
        kept = load_results(tmp_path / "pilot.jsonl")
    assert set(kept) == {cell.key for cell in cells}


def test_a_corrupt_line_before_the_end_is_an_error(personas: list[Persona], tmp_path: Path) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    lines = (tmp_path / "pilot.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "pilot.jsonl").write_text('{"key": "S1/0/0"}\n' + "".join(lines), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_results(tmp_path / "pilot.jsonl")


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


def test_a_no_persona_prompt_holds_no_survey_fields() -> None:
    system = Cell(persona=None, arm=ARMS[0]).prompt(free_text_first=True).system
    # The fields a persona text is built from (personas.persona_text), none of which may appear here.
    for field in ("income", "education", "race", "Hispanic", "rent", "household", "confidence", "region"):
        assert field.lower() not in system.lower()
    assert NO_PERSONA in system
    assert not any(ch.isdigit() for ch in system)


def test_no_persona_calls_are_distinct_cells_that_alternate_option_order(tmp_path: Path) -> None:
    cells = [Cell(persona=None, arm=ARMS[0], call_index=i) for i in range(4)]
    fake = FakeBackend(reply=VALID)
    results = run(cells, CachedBackend(fake, cache_dir=tmp_path / "cache"), tmp_path)
    assert len(fake.requests) == 4
    assert len(results) == 4
    orders = [results[cell.key].option_order for cell in cells]
    assert orders[0] == orders[2] == tuple(Action)
    assert orders[1] == orders[3] == tuple(Action)[::-1]
    assert all(record.persona_id is None for record in results.values())


def test_the_same_cell_in_two_runs_is_two_model_calls(personas: list[Persona], tmp_path: Path) -> None:
    # Pilot replies informed the design, so a main run must never reuse them from the cache.
    fake = FakeBackend(reply=VALID)
    cached = CachedBackend(fake, cache_dir=tmp_path / "cache")
    cells = grid(personas[:1], arms=ARMS[:1])
    for run_name in ("pilot", "main"):
        run_cells(cells, run=run_name, model=MODEL, backend=cached, results_dir=tmp_path)
    assert len(fake.requests) == 2
    run_cells(cells, run="main", model=MODEL, backend=cached, results_dir=tmp_path / "again")
    assert len(fake.requests) == 2


def test_resuming_with_another_backend_version_is_refused(personas: list[Persona], tmp_path: Path) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    upgraded = FakeBackend(reply=VALID)
    upgraded.version = "fake 2.0"
    with pytest.raises(RunSettingsError, match="version"):
        run(grid(personas), upgraded, tmp_path)
    assert upgraded.requests == []


def test_resuming_records_from_another_harness_version_is_refused(
    personas: list[Persona], tmp_path: Path
) -> None:
    run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)
    path = tmp_path / "pilot.jsonl"
    path.write_text(
        path.read_text().replace(f'"harness_version":"{HARNESS_VERSION}"', '"harness_version":"0"')
    )
    with pytest.raises(RunSettingsError, match="version"):
        run(grid(personas[:1]), FakeBackend(reply=VALID), tmp_path)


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
