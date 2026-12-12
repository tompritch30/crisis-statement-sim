import re
from pathlib import Path

import pytest

from statement_sim.responses import Action, Answer
from statement_sim.stimulus import (
    ARMS,
    FIFTH_ARMS,
    RECALL_ARMS,
    REWORDED_ARMS,
    Arm,
    build_prompt,
    option_order,
)

DECISIONS = Path(__file__).resolve().parents[1] / "docs" / "DECISIONS.md"
PERSON = "I'm 52. I live in a mobile home in a rural area."
MAIN = {arm.id: arm for arm in ARMS}


def test_the_four_statements_are_the_briefs_verbatim() -> None:
    assert MAIN["S1"].statement == (
        "People trusted us to make a safe product. We fell short, and I take responsibility "
        "for how we respond and make this right."
    )
    assert MAIN["S2"].statement == (
        "We'll explain what we knew and when, how we're determining which units may be affected, "
        "and what we're still investigating."
    )
    assert MAIN["S3"].statement == (
        "We'll commission an independent review of the incident and our response, "
        "and we'll publish its findings."
    )
    assert MAIN["S4"].statement == (
        "We're recalling the affected units and halting shipments today. "
        "We're also checking whether other models are affected."
    )


@pytest.mark.parametrize("arm", [*ARMS[1:], *REWORDED_ARMS, *FIFTH_ARMS], ids=lambda arm: arm.id)
def test_every_arm_has_the_same_frame_and_differs_only_in_its_statement(arm: Arm) -> None:
    reference = build_prompt(PERSON, ARMS[0], persona_id=0)
    prompt = build_prompt(PERSON, arm, persona_id=0)
    assert not arm.recall_announced
    assert (prompt.system_prefix, prompt.system) == (reference.system_prefix, reference.system)
    assert prompt.user == reference.user.replace(ARMS[0].statement, arm.statement)


def test_recall_arms_add_the_recall_to_the_facts_and_keep_the_statement() -> None:
    assert [arm.statement for arm in RECALL_ARMS] == [MAIN[i].statement for i in ("S1", "S2", "S3", "S4")]
    assert not {arm.id for arm in (*RECALL_ARMS, *REWORDED_ARMS)} & set(MAIN)
    for arm in RECALL_ARMS:
        assert arm.recall_announced
        main = MAIN[arm.id.split("-")[0]]
        assert build_prompt(PERSON, arm, 0).user != build_prompt(PERSON, main, 0).user
    first = build_prompt(PERSON, RECALL_ARMS[0], persona_id=0)
    for arm in RECALL_ARMS[1:]:
        assert build_prompt(PERSON, arm, 0).user == first.user.replace(
            RECALL_ARMS[0].statement, arm.statement
        )


def test_the_fifth_statement_is_the_frozen_text_and_adds_to_s4_without_changing_it() -> None:
    # The independent source is the text frozen in DECISIONS.md before the run (row 17).
    frozen = re.search(r'S5 text \(frozen before running\): "(.+)"', DECISIONS.read_text(encoding="utf-8"))
    assert frozen is not None
    (s5,) = FIFTH_ARMS
    assert (s5.id, s5.statement) == ("S5", frozen.group(1))
    first, second = MAIN["S4"].statement.split(". ", 1)
    assert s5.statement.startswith(first + ".")
    assert s5.statement.endswith(second)


def test_the_person_goes_after_the_shared_instructions_and_nowhere_else() -> None:
    prompt = build_prompt(PERSON, ARMS[0], persona_id=0)
    other = build_prompt("I'm 23. I rent an apartment.", ARMS[0], persona_id=0)
    assert PERSON in prompt.system
    assert PERSON not in prompt.system_prefix
    assert (other.system_prefix, other.user) == (prompt.system_prefix, prompt.user)


def test_the_prompt_hash_changes_with_anything_the_model_sees() -> None:
    base = build_prompt(PERSON, ARMS[0], persona_id=0).sha256
    assert build_prompt(PERSON, ARMS[0], persona_id=2).sha256 == base
    assert build_prompt("I'm 23.", ARMS[0], persona_id=0).sha256 != base
    assert build_prompt(PERSON, ARMS[1], persona_id=0).sha256 != base
    assert build_prompt(PERSON, ARMS[0], persona_id=1).sha256 != base
    assert build_prompt(PERSON, ARMS[0], persona_id=0, free_text_first=True).sha256 != base


@pytest.mark.parametrize(("persona_id", "reversed_"), [(0, False), (1, True), (2, False), (37, True)])
def test_options_run_forward_for_even_personas_and_reversed_for_odd_in_text_and_schema(
    persona_id: int, reversed_: bool
) -> None:
    forward = tuple(Action)
    assert option_order(persona_id) == (forward[::-1] if reversed_ else forward)
    prompt = build_prompt(PERSON, ARMS[0], persona_id)
    assert prompt.option_order == option_order(persona_id)
    positions = [prompt.user.index(action.value) for action in prompt.option_order]
    assert positions == sorted(positions)
    # The enum is visible to the model; a fixed order there would undo the counterbalancing.
    assert prompt.schema["properties"]["action"]["enum"] == [action.value for action in prompt.option_order]


@pytest.mark.parametrize("free_text_first", [False, True])
def test_the_schema_asks_for_exactly_the_answer_fields_in_the_order_of_the_questions(
    free_text_first: bool,
) -> None:
    prompt = build_prompt(PERSON, ARMS[0], 0, free_text_first=free_text_first)
    keys = list(prompt.schema["properties"])
    assert set(keys) == set(prompt.schema["required"]) == set(Answer.model_fields)
    assert prompt.schema["additionalProperties"] is False
    positions = [prompt.user.index(f'"{key}"') for key in keys]
    assert positions == sorted(positions)
    # Free text first moves only the gut reaction to the front; what they still want stays last.
    assert keys[0] == ("reaction" if free_text_first else "action")
    assert [k for k in keys if k != "reaction"] == [
        "action",
        "check_or_contact",
        "trust",
        "buy_again",
        "still_want",
    ]
