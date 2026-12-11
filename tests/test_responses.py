import json

import pytest

from statement_sim.responses import Action, Failure, parse_reply


def reply(**changes: object) -> str:
    fields: dict[str, object] = {
        "action": Action.STOP_UNTIL_NEWS.value,
        "check_or_contact": 80,
        "trust": 4,
        "buy_again": 3,
        "reaction": "Scary, I used it last night.",
        "still_want": "Which serial numbers are affected.",
    }
    fields.update(changes)
    return json.dumps({k: v for k, v in fields.items() if v is not None})


def test_a_valid_reply_becomes_an_answer() -> None:
    parsed = parse_reply(reply())
    assert parsed.failure is None
    assert parsed.answer is not None
    assert (parsed.answer.action, parsed.answer.check_or_contact) == (Action.STOP_UNTIL_NEWS, 80)
    assert (parsed.answer.trust, parsed.answer.buy_again) == (4, 3)
    assert parsed.answer.still_want == "Which serial numbers are affected."


def test_key_order_in_the_reply_does_not_matter() -> None:
    shuffled = json.dumps(dict(reversed(list(json.loads(reply()).items()))))
    assert parse_reply(shuffled).answer == parse_reply(reply()).answer


def test_one_markdown_fence_is_stripped_and_counted() -> None:
    fenced = parse_reply(f"```json\n{reply()}\n```")
    plain = parse_reply(reply())
    assert fenced.answer == plain.answer
    assert (fenced.fenced, plain.fenced) == (True, False)


@pytest.mark.parametrize(
    ("text", "failure"),
    [
        ("", Failure.EMPTY),
        ("  \n", Failure.EMPTY),
        ("I'm not comfortable role-playing this scenario.", Failure.NO_JSON),
        (reply()[:-25], Failure.TRUNCATED),
        ("```json\n" + reply()[:-25], Failure.TRUNCATED),
        (reply(action="Throw it in the trash"), Failure.INVALID),
        (reply(action=3), Failure.INVALID),
        (reply(trust=11), Failure.INVALID),
        (reply(check_or_contact=-1), Failure.INVALID),
        (reply(trust="7"), Failure.INVALID),
        (reply(trust=7.5), Failure.INVALID),
        (reply(buy_again=True), Failure.INVALID),
        (reply(buy_again=None), Failure.INVALID),
        (reply(mood="calm"), Failure.INVALID),
        (reply(still_want=""), Failure.INVALID),
        (f"Here is my answer: {reply()}", Failure.INVALID),
        (f"```json\n{reply()}\n```\n```json\n{reply()}\n```", Failure.INVALID),
        ("[1, 80, 4, 3]", Failure.INVALID),
    ],
)
def test_bad_replies_get_a_typed_failure_and_no_answer(text: str, failure: Failure) -> None:
    parsed = parse_reply(text)
    assert (parsed.failure, parsed.answer) == (failure, None)


@pytest.mark.parametrize(
    ("stop_reason", "failure"), [("refusal", Failure.REFUSED), ("max_tokens", Failure.TRUNCATED)]
)
def test_the_backend_stop_reason_overrides_whatever_text_came_back(
    stop_reason: str, failure: Failure
) -> None:
    # A refused or cut-off reply can still hold valid-looking JSON; it is not an answer.
    parsed = parse_reply(reply(), stop_reason=stop_reason)
    assert (parsed.failure, parsed.answer) == (failure, None)


@pytest.mark.parametrize("stop_reason", [None, "end_turn", "tool_use"])
def test_a_normal_stop_reason_leaves_the_reply_to_the_parser(stop_reason: str | None) -> None:
    assert parse_reply(reply(), stop_reason=stop_reason).answer is not None


@pytest.mark.parametrize(
    ("action", "stopped"),
    [
        (Action.KEEP_USING, False),
        (Action.KEEP_WATCHING, False),
        (Action.STOP_UNTIL_NEWS, True),
        (Action.STOP_FOR_REFUND, True),
        (Action.GET_RID, True),
    ],
)
def test_stopped_means_one_of_the_three_stop_options(action: Action, stopped: bool) -> None:
    answer = parse_reply(reply(action=action.value)).answer
    assert answer is not None
    assert answer.stopped is stopped
