from pathlib import Path

import pytest

from scripts.run_study import RUNS, ordered_cells
from statement_sim.personas import Persona

PERSONAS = Path(__file__).resolve().parents[1] / "data" / "personas.jsonl"
STATEMENTS = ("S1", "S2", "S3", "S4")


@pytest.fixture(scope="module")
def personas() -> list[Persona]:
    return [Persona.model_validate_json(line) for line in PERSONAS.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("name", "arms", "persona_ids", "calls", "count"),
    [
        ("main", (*STATEMENTS, "C0", "N"), tuple(range(100)), (0,), 600),
        ("retest", (*STATEMENTS, "C0", "N"), tuple(range(30)), (1,), 180),
        ("recall-constant", tuple(f"{s}-recall" for s in STATEMENTS), tuple(range(100)), (0,), 400),
        ("no-persona", (*STATEMENTS, "C0"), None, tuple(range(25)), 125),
        ("rewording", ("S4-rw", "S1-rw"), tuple(range(100)), (0,), 200),
        ("fifth-statement", ("S4", "S5"), tuple(range(100)), (0,), 200),
    ],
)
def test_main_runs_are_defined_as_the_plan_says(
    personas: list[Persona],
    name: str,
    arms: tuple[str, ...],
    persona_ids: tuple[int, ...] | None,
    calls: tuple[int, ...],
    count: int,
) -> None:
    spec = RUNS[name]
    assert (spec.arm_ids, spec.persona_ids, spec.call_indices) == (arms, persona_ids, calls)
    assert (spec.model, spec.effort, spec.free_text_first) == ("claude-sonnet-5-5", "low", True)
    cells = ordered_cells(name, personas)
    assert len({cell.key for cell in cells}) == len(cells) == count


def test_cells_run_in_a_fixed_shuffled_order_not_arm_by_arm(personas: list[Persona]) -> None:
    order = [cell.key for cell in ordered_cells("main", personas)]
    assert order == [cell.key for cell in ordered_cells("main", personas)]
    first_arms = {key.split("/")[0] for key in order[:100]}
    assert len(first_arms) == 6
