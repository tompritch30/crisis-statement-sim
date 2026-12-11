"""The needs codebook on hand-written answers, and the agreement measures, on hand-worked values."""

import json

import numpy as np
import pytest

from statement_sim.needs import (
    NEEDS,
    Need,
    agreement,
    code,
    coding_request,
    parse_coding,
    sample_keys,
    shares,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "How do I tell if mine is one of the affected units, and do I get a refund?",
            {"check_unit", "refund_replacement"},
        ),
        ("Which serial numbers are affected?", {"check_unit"}),
        ("Is my air fryer one of the recalled ones?", {"check_unit"}),
        ("I want to know if my specific unit is covered.", {"check_unit"}),
        ("I want my money back or a new one.", {"refund_replacement"}),
        ("How long will the replacement take to arrive?", {"refund_replacement", "timeline"}),
        ("When will I get my refund? I don't want to wait forever.", {"refund_replacement", "timeline"}),
        ("What caused the overheating, and are the other models safe?", {"cause", "other_products"}),
        ("I want to know what actually went wrong with it.", {"cause"}),
        ("Also what exactly was wrong with it.", {"cause"}),
        ("Are any of their other products at risk too?", {"other_products"}),
        # Negatives: words that look like a need but are not one.
        ("I want to know what they knew and when.", {"other"}),  # a past "when" is not a timeline
        ("And how long they sat on it.", {"other"}),  # nor a past "how long"
        ("Why did it take a fire for them to say anything?", {"other"}),  # about the company, not the fault
        ("Nothing really, I'll keep using it because it works fine.", {"other"}),  # "because" is not a cause
        ("Just tell me straight if it's safe to use.", {"other"}),
        ("How do I get them to take my call?", {"other"}),  # "how do I" without tell/check/know
    ],
)
def test_the_codebook_labels_hand_written_answers(text: str, expected: set[str]) -> None:
    assert code(text) == expected


def test_other_is_only_coded_when_no_named_need_is() -> None:
    assert code("Refund please, and what caused it?") == {"refund_replacement", "cause"}
    assert "other" not in code("Refund please, and what caused it?")
    assert code("No idea.") == {"other"}


def test_shares_count_each_need_once_per_answer() -> None:
    codes: list[frozenset[Need]] = [
        frozenset({"check_unit", "refund_replacement"}),
        frozenset({"check_unit"}),
        frozenset({"other"}),
        frozenset({"refund_replacement", "cause"}),
    ]
    got = shares(codes)
    assert got == {
        "check_unit": 0.5,
        "refund_replacement": 0.5,
        "timeline": 0.0,
        "cause": 0.25,
        "other_products": 0.0,
        "other": 0.25,
    }


def test_the_sample_is_distinct_reproducible_and_ignores_input_order() -> None:
    keys = [f"S{a}/{p}/0" for a in range(1, 5) for p in range(100)]
    first = sample_keys(keys, 60, np.random.default_rng(7))
    assert len(set(first)) == 60
    assert first == sample_keys(reversed(keys), 60, np.random.default_rng(7))
    assert first != sample_keys(keys, 60, np.random.default_rng(8))


def test_agreement_per_need_on_hand_worked_values() -> None:
    # check_unit: rules yes yes no no, model yes no no no -> agree 3/4; chance .5*.25 + .5*.75 = .5;
    # kappa (.75 - .5) / (1 - .5) = .5. refund: both yes on all four -> agree 1, kappa undefined.
    pairs: list[tuple[frozenset[Need], frozenset[Need]]] = [
        (frozenset({"check_unit", "refund_replacement"}), frozenset({"check_unit", "refund_replacement"})),
        (frozenset({"check_unit", "refund_replacement"}), frozenset({"refund_replacement"})),
        (frozenset({"refund_replacement"}), frozenset({"refund_replacement"})),
        (frozenset({"refund_replacement"}), frozenset({"refund_replacement"})),
    ]
    by_need = {a.need: a for a in agreement(pairs)}
    unit = by_need["check_unit"]
    assert (unit.n, unit.rules_yes, unit.model_yes, unit.agreement) == (4, 2, 1, 0.75)
    assert unit.kappa == pytest.approx(0.5)
    assert (by_need["refund_replacement"].agreement, by_need["refund_replacement"].kappa) == (1.0, None)


def test_the_model_coder_gets_the_six_labels_as_a_schema_and_its_reply_parses() -> None:
    request = coding_request("Refund?", model="m", effort="low", run="needs-check", arm_id="S4")
    assert request.json_schema is not None
    assert request.json_schema["required"] == list(NEEDS)
    assert (request.run, request.effort, request.arm_id) == ("needs-check", "low", "S4")
    assert "Refund?" in request.prompt
    reply = dict.fromkeys(NEEDS, False) | {"refund_replacement": True}
    labels = parse_coding(json.dumps(reply))
    assert labels is not None
    assert labels.needs == {"refund_replacement"}


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        json.dumps(dict.fromkeys(NEEDS[:-1], False)),  # a label missing
        json.dumps(dict.fromkeys(NEEDS, False) | {"safety": True}),  # an extra label
        json.dumps(dict.fromkeys(NEEDS, "yes")),  # not booleans
    ],
)
def test_a_reply_that_is_not_exactly_the_six_booleans_is_no_coding(reply: str) -> None:
    assert parse_coding(reply) is None
