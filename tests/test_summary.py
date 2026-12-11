import math

import pytest

from statement_sim.responses import Action, Answer, Failure
from statement_sim.runner import Record
from statement_sim.summary import summarise


def record(
    arm_id: str,
    persona_id: int | None,
    action: Action | None = None,
    *,
    call_index: int = 0,
    trust: int = 5,
    check: int = 50,
    failure: Failure | None = None,
    text: str = "Not great.",
) -> Record:
    answer = (
        None
        if action is None
        else Answer(
            action=action,
            check_or_contact=check,
            trust=trust,
            buy_again=5,
            reaction=text,
            still_want="Refund.",
        )
    )
    return Record(
        key=f"{arm_id}/{persona_id}/{call_index}",
        run="t",
        arm_id=arm_id,
        persona_id=persona_id,
        call_index=call_index,
        attempt=0 if answer else 1,
        option_order=tuple(Action),
        free_text_first=False,
        prompt_sha256="x",
        requested_model="m",
        effort="low",
        harness_version="2",
        backend_version="v",
        served_model="m",
        stop_reason="end_turn",
        raw_text="",
        fenced=False,
        answer=answer,
        failure=failure,
        input_tokens=0,
        output_tokens=0,
        cost_usd=None,
    )


def test_stop_share_counts_all_three_stop_options_among_valid_answers_only() -> None:
    records = [
        record("C0", 0, Action.STOP_UNTIL_NEWS),
        record("C0", 1, Action.GET_RID),
        record("C0", 2, Action.STOP_FOR_REFUND),
        record("C0", 3, Action.KEEP_WATCHING),
        record("C0", 4, Action.KEEP_USING),
        record("C0", 5, failure=Failure.INVALID),
    ]
    [arm] = summarise(records)
    assert arm.n_cells == 6
    assert arm.n_valid == 5
    assert arm.stop_share == pytest.approx(3 / 5)
    assert arm.actions_used == set(Action)


def test_failures_are_counted_by_type_per_arm() -> None:
    records = [
        record("N", 0, failure=Failure.INVALID),
        record("N", 1, failure=Failure.INVALID),
        record("N", 2, failure=Failure.NO_JSON),
        record("S4", 0, Action.KEEP_USING),
        record("S4", 1, failure=Failure.REFUSED),
    ]
    n, s4 = summarise(records)
    assert (n.arm_id, s4.arm_id) == ("N", "S4")
    assert dict(n.failures) == {Failure.INVALID: 2, Failure.NO_JSON: 1}
    assert n.n_valid == 0
    assert n.stop_share is None
    assert dict(s4.failures) == {Failure.REFUSED: 1}
    assert s4.stop_share == 0.0


def test_spread_averages_each_personas_calls_before_taking_mean_and_sd() -> None:
    # Persona 0's two calls average to trust 3; persona 1 says 7. Mean 5, SD sqrt(8) by hand.
    records = [
        record("C0", 0, Action.KEEP_USING, trust=2, check=10),
        record("C0", 0, Action.KEEP_USING, call_index=1, trust=4, check=30),
        record("C0", 1, Action.KEEP_USING, trust=7, check=60),
    ]
    [arm] = summarise(records)
    assert arm.trust is not None
    assert arm.check_or_contact is not None
    assert arm.trust.mean == pytest.approx(5.0)
    assert arm.trust.sd == pytest.approx(math.sqrt(8))
    assert arm.check_or_contact.mean == pytest.approx(40.0)
    assert arm.check_or_contact.sd == pytest.approx(math.sqrt(800))


def test_spread_is_absent_with_one_persona() -> None:
    [arm] = summarise([record("C0", 0, Action.KEEP_USING)])
    assert arm.trust is None


def test_stock_phrases_counted_case_insensitively_as_whole_words() -> None:
    records = [
        record("C0", 0, Action.KEEP_USING, text="I appreciate the Transparency, it's reassuring."),
        record("C0", 1, Action.KEEP_USING, text="Nontransparent nonsense."),
    ]
    [arm] = summarise(records)
    assert arm.stock_phrase_hits == 3
    assert arm.stock_phrase_answers == 1


def test_each_no_persona_call_counts_as_its_own_respondent() -> None:
    # No persona to average over, so the spread is across calls: trust 2, 4, 6 gives mean 4, SD 2.
    records = [record("C0", None, Action.KEEP_USING, call_index=i, trust=t) for i, t in enumerate((2, 4, 6))]
    [arm] = summarise(records)
    assert arm.trust is not None
    assert arm.trust.mean == pytest.approx(4.0)
    assert arm.trust.sd == pytest.approx(2.0)
