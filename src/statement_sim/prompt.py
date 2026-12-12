"""One call's prompt (instructions, person block, user prompt, JSON schema) and the reply check.

Every arm gets the same frame and questions; only the statement (and, for recall-held-constant
arms, one sentence of facts) changes. Arm ids never reach the model. With the same person text,
a prompt is byte for byte v1's (a test rebuilds v1's recorded prompt hashes).
"""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from statement_sim.config import Arm, Frame, Question

Answer = dict[str, int | str]
# Claude Code caches the system text above a line holding only this marker separately and drops the
# line before the model sees it. v1 sent it; the API adapters take it out.
BOUNDARY = "__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__"


@dataclass(frozen=True)
class Prompt:
    instructions: str  # shared by every call
    person: str  # the <person> block
    user: str
    schema: dict[str, Any]

    @property
    def system(self) -> str:
        return f"{self.instructions}\n{BOUNDARY}\n{self.person}"

    @property
    def sha256(self) -> str:
        """Fingerprint of everything the model sees (v1's formula), so a resumed run can tell if it changed."""
        parts = [self.instructions, self.person, self.user, json.dumps(self.schema, sort_keys=True)]
        return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def options(question: Question, persona_id: int) -> tuple[str, ...]:
    """Forward for even persona ids, reversed for odd, so every arm sees both orders equally."""
    return question.options if persona_id % 2 == 0 else question.options[::-1]


def schema(questions: tuple[Question, ...], persona_id: int) -> dict[str, Any]:
    """The answer's JSON schema, properties in question order, choices in the order shown."""

    def prop(q: Question) -> dict[str, Any]:
        if q.kind == "choice":
            return {"type": "string", "enum": list(options(q, persona_id))}
        if q.kind == "scale":
            return {"maximum": q.max, "minimum": q.min, "type": "integer"}
        return {"maxLength": q.max_length, "minLength": 1, "type": "string"}

    return {
        "type": "object",
        "properties": {q.key: prop(q) for q in questions},
        "required": [q.key for q in questions],
        "additionalProperties": False,
    }


def build(frame: Frame, person: str, arm: Arm, questions: tuple[Question, ...], persona_id: int) -> Prompt:
    lines = []
    for q in questions:
        lines.append(f'"{q.key}": {q.text}')
        lines.extend(f"- {o}" for o in options(q, persona_id) if q.kind == "choice")
    return Prompt(
        instructions=frame.instructions,
        person=frame.person.format(person=person),
        user=frame.user.format(facts=arm.facts, statement=arm.statement, questions="\n".join(lines)),
        schema=schema(questions, persona_id),
    )


class Failure(StrEnum):
    EMPTY = "empty"
    REFUSED = "refused"  # the provider reported a refusal
    BLOCKED = "blocked"  # the provider blocked the prompt or returned no candidate
    TRUNCATED = "truncated"  # cut off at the output token limit
    CONTEXT_EXCEEDED = "context_exceeded"  # the prompt did not fit the model's context window
    NO_JSON = "no_json"  # prose only
    INVALID = "invalid"  # JSON that is malformed or not a valid answer
    WRONG_MODEL = "wrong_model"  # served model is not the one asked for


_STOPS = {"refusal": Failure.REFUSED, "blocked": Failure.BLOCKED, "max_tokens": Failure.TRUNCATED}
_STOPS["context_exceeded"] = Failure.CONTEXT_EXCEEDED


def check(parsed: object, questions: tuple[Question, ...]) -> Answer | None:
    """The answer if `parsed` has exactly the question keys with allowed values, else None.

    Strict on purpose: repairing a malformed answer would record an answer nobody gave.
    """
    if not isinstance(parsed, dict) or set(parsed) != {q.key for q in questions}:
        return None
    for q in questions:
        v = parsed[q.key]
        if q.kind == "scale":
            ok = type(v) is int and q.min <= v <= q.max
        elif q.kind == "choice":
            ok = v in q.options
        else:
            ok = isinstance(v, str) and len(v.strip()) > 0 and len(v) <= q.max_length
        if not ok:
            return None
    return {q.key: parsed[q.key] for q in questions}


def judge(text: str, stop: str | None, questions: tuple[Question, ...]) -> Answer | Failure:
    """A reply as an answer or a typed failure. The provider's stop reason wins over the text."""
    if stop in _STOPS:
        return _STOPS[stop]
    if not text.strip():
        return Failure.EMPTY
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return Failure.NO_JSON if "{" not in text else Failure.INVALID
    answer = check(parsed, questions)
    return Failure.INVALID if answer is None else answer
