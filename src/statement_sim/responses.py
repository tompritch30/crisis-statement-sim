"""What a persona answers, and how a raw model reply becomes that answer or a typed failure.

Parsing is strict on purpose: a reply is either exactly the answer object (optionally
inside one markdown fence) or a failure. Repairing malformed JSON would turn model
errors into answers nobody gave.
"""

import json
import re
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Action(StrEnum):
    """The 24-hour options. Each value is the exact text shown to the model and expected back.

    Text rather than letters or numbers: models favour the first label ("A", "1").
    """

    KEEP_USING = "Keep using it as normal"
    KEEP_WATCHING = "Keep using it, but keep an eye on it"
    STOP_UNTIL_NEWS = "Stop using it until I hear more"
    STOP_FOR_REFUND = "Stop using it and look for a refund or replacement"
    GET_RID = "Get rid of it"


STOP_ACTIONS = frozenset({Action.STOP_UNTIL_NEWS, Action.STOP_FOR_REFUND, Action.GET_RID})


class Answer(BaseModel):
    """One persona's answer. Field names are the JSON keys the model is asked for."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    action: Action
    check_or_contact: int = Field(ge=0, le=100)
    trust: int = Field(ge=0, le=10)
    buy_again: int = Field(ge=0, le=10)
    reaction: str = Field(min_length=1, max_length=500)
    still_want: str = Field(min_length=1, max_length=500)

    @property
    def stopped(self) -> bool:
        """The primary outcome: the persona stops using the air fryer, whichever stop option it picked."""
        return self.action in STOP_ACTIONS


class Failure(StrEnum):
    EMPTY = "empty"
    REFUSED = "refused"  # the backend reported stop_reason "refusal"
    NO_JSON = "no_json"  # prose only: a declined persona, a failed schema run, or an off-format answer
    TRUNCATED = "truncated"  # stop_reason "max_tokens", or a JSON object that was cut off
    INVALID = "invalid"  # JSON that is malformed, wrapped in prose, or not a valid Answer
    WRONG_MODEL = "wrong_model"  # set by the runner, never by the parser: served model != requested


@dataclass(frozen=True)
class Parsed:
    answer: Answer | None
    failure: Failure | None
    fenced: bool


_FENCED = re.compile(r"```[A-Za-z]*\n(.*)\n```", re.DOTALL)


def _unfence(text: str) -> tuple[str, bool]:
    match = _FENCED.fullmatch(text)
    if match and "```" not in match.group(1):
        return match.group(1), True
    if text.startswith("```") and text.count("```") == 1:
        # Opened and never closed: only a cut-off reply looks like this.
        return text.partition("\n")[2], True
    return text, False


_STOP_REASON_FAILURES = {"refusal": Failure.REFUSED, "max_tokens": Failure.TRUNCATED}


def parse_reply(text: str, stop_reason: str | None = None) -> Parsed:
    """The answer in `text`, or why there is none. A refusal or cut-off stop reason wins over the text."""
    if stop_reason in _STOP_REASON_FAILURES:
        return Parsed(answer=None, failure=_STOP_REASON_FAILURES[stop_reason], fenced=False)
    stripped = text.strip()
    if not stripped:
        return Parsed(answer=None, failure=Failure.EMPTY, fenced=False)
    body, fenced = _unfence(stripped)
    try:
        json.loads(body)
    except json.JSONDecodeError:
        if "{" not in body:
            failure = Failure.NO_JSON
        elif body.startswith("{") and not body.endswith("}"):
            failure = Failure.TRUNCATED
        else:
            failure = Failure.INVALID
        return Parsed(answer=None, failure=failure, fenced=fenced)
    try:
        answer = Answer.model_validate_json(body)
    except ValidationError:
        return Parsed(answer=None, failure=Failure.INVALID, fenced=fenced)
    return Parsed(answer=answer, failure=None, fenced=fenced)
