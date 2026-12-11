"""What each persona is shown and asked: the arms, the shared frame, the questions and the reply schema.

Every arm gets the same frame and questions; only the CEO's statement (and, for the
recall-held-constant arms, one sentence of incident facts) changes. Arm ids never
reach the model.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from statement_sim.responses import Action, Answer


@dataclass(frozen=True)
class Arm:
    id: str
    statement: str
    recall_announced: bool = False


_S1 = (
    "People trusted us to make a safe product. We fell short, and I take responsibility "
    "for how we respond and make this right."
)
_S2 = (
    "We'll explain what we knew and when, how we're determining which units may be affected, "
    "and what we're still investigating."
)
_S3 = (
    "We'll commission an independent review of the incident and our response, and we'll publish its findings."
)
_S4 = (
    "We're recalling the affected units and halting shipments today. "
    "We're also checking whether other models are affected."
)

ARMS: tuple[Arm, ...] = (
    Arm("S1", _S1),
    Arm("S2", _S2),
    Arm("S3", _S3),
    Arm("S4", _S4),
    Arm("C0", "We're aware of the reports and are looking into them."),
    Arm(
        "N",
        "We're aware of a very small number of reports. Our products meet all applicable safety "
        "standards, and we have no evidence of a wider problem with this model.",
    ),
)
RECALL_ARMS: tuple[Arm, ...] = tuple(
    Arm(f"{arm.id}-recall", arm.statement, recall_announced=True) for arm in ARMS[:4]
)
# PREREG rule 5: main's top two (S4, S1), each reworded once keeping the meaning. Frozen in
# docs/DECISIONS.md ("Rewording texts") after `main` and before any rewording call.
REWORDED_ARMS: tuple[Arm, ...] = (
    Arm(
        "S4-rw",
        "As of today we're recalling the units that may be affected and have stopped shipping them. "
        "We're also looking at whether any of our other models have the same problem.",
    ),
    Arm(
        "S1-rw",
        "Our customers relied on us for a safe product. We didn't deliver that, and it's on me to make "
        "sure we respond properly and put it right.",
    ),
)

# DECISIONS rows 17-18: S4 plus how to check your unit and what affected owners get, the need the
# free text asked for most. Frozen in docs/DECISIONS.md before any fifth-statement call.
FIFTH_ARMS: tuple[Arm, ...] = (
    Arm(
        "S5",
        "We're recalling the affected units and halting shipments today. You can check whether your "
        "unit is affected by entering its serial number on our website or calling our helpline, and "
        "every affected owner can choose a full refund or a free replacement. We're also checking "
        "whether other models are affected.",
    ),
)

# The no-persona baseline (PLAN check 3): the same frame and questions with no survey facts,
# to show whether the personas change the answers at all.
NO_PERSONA = "I'm a US adult who owns this air fryer."

# Fictional, so the model has no real brand history to draw on.
_BRAND, _MODEL = "Brevona", "CrispMax 6"

# Words that describe the statements (responsibility, openness, recall) are kept out of
# this text: naming a quality would tell the model which statement it is meant to reward.
_INSTRUCTIONS = """\
<purpose>
This is a research simulation of how ordinary US households react to a product-safety news story. \
The study needs the real range of reactions people have: indifferent, busy, worried, angry, trusting, \
confused, cynical. One person's honest answer is more useful to it than a balanced or sensible one.
The software running the survey may add its own details (dates, folders, account info). \
They describe the software, not the person, so leave them out of the answer.
</purpose>

<how_to_answer>
You are the person described below, answering a short survey. Answer as they would act in the next \
24 hours, given their money, time, home and habits, because the study measures what people do, not \
what they should do.
Use the words they would use.
They read the news once, maybe skimmed it on a phone, and may not have heard about it before.
"Not sure", "didn't really register" and "wouldn't bother" are real answers when they fit this person.
</how_to_answer>

<patterns_that_are_wrong_here>
- Judging the statement the way a PR or communications professional would.
- Speaking as an AI, or adding comments about ethics or safety advice.
- Being more consistent, precise or knowledgeable than a real person would be.
- Picking the middle of a scale because you are unsure.
- Giving the sensible answer this person would not actually act on.
- Answering for people in general instead of this one person.
- Making the person's race, region or income the reason for their reaction.
</patterns_that_are_wrong_here>"""

_QUESTIONS = {
    "action": "What will you do with your air fryer in the next 24 hours? "
    "Give exactly one of these options, word for word:",
    "check_or_contact": "How likely are you to check whether your unit is affected, or to contact "
    "the company? 0 = I definitely won't, 100 = I definitely will.",
    "trust": "How much do you trust the company now? 0 = not at all, 10 = completely.",
    "buy_again": "Would you buy from this brand again? 0 = definitely not, 10 = definitely.",
    "reaction": "Your gut reaction to this news, in a sentence or two, in your own words.",
    "still_want": "In a sentence or two, what do you still want to know or get from the company?",
}


@dataclass(frozen=True)
class Prompt:
    """What one call sends: shared instructions, then this person, then the user prompt and schema."""

    system_prefix: str
    system: str
    user: str
    schema: dict[str, Any]
    option_order: tuple[Action, ...]

    @property
    def sha256(self) -> str:
        """Fingerprint of everything the model sees, so a resumed run can tell if the prompt changed."""
        parts = [self.system_prefix, self.system, self.user, json.dumps(self.schema, sort_keys=True)]
        return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def option_order(persona_id: int) -> tuple[Action, ...]:
    """Forward for even persona ids, reversed for odd, so every arm sees both orders equally."""
    forward = tuple(Action)
    return forward if persona_id % 2 == 0 else forward[::-1]


def _question_order(free_text_first: bool) -> list[str]:
    structured = ["action", "check_or_contact", "trust", "buy_again"]
    if free_text_first:
        return ["reaction", *structured, "still_want"]
    return [*structured, "reaction", "still_want"]


def _schema(keys: list[str], order: tuple[Action, ...]) -> dict[str, Any]:
    """Answer's JSON schema, self-contained, with properties in question order.

    The model sees the schema, so pydantic's titles and the class docstring are dropped
    and the Action enum is inlined in the order the options were shown: only types,
    allowed values and ranges remain.
    """
    generated = Answer.model_json_schema()
    properties = {
        name: {k: v for k, v in spec.items() if k != "title"}
        for name, spec in generated["properties"].items()
    }
    properties["action"] = {"type": "string", "enum": [action.value for action in order]}
    return {
        "type": "object",
        "properties": {key: properties[key] for key in keys},
        "required": keys,
        "additionalProperties": False,
    }


def build_prompt(person: str, arm: Arm, persona_id: int, free_text_first: bool = False) -> Prompt:
    """Shared instructions, this person, the user prompt (facts, statement, questions) and the schema.

    `free_text_first` asks for the gut reaction before the structured answers; the
    pilot decides which order the study uses.
    """
    order = option_order(persona_id)
    keys = _question_order(free_text_first)
    recall = " The company has announced a recall of affected units." if arm.recall_announced else ""
    questions = []
    for key in keys:
        questions.append(f'"{key}": {_QUESTIONS[key]}')
        if key == "action":
            questions.extend(f"- {action.value}" for action in order)
    user = (
        f"You own a {_BRAND} {_MODEL} air fryer and used it this week. News outlets report that some "
        f"{_MODEL} units have overheated and a few have caught fire.{recall}\n\n"
        f'The company\'s CEO said in a statement reported by news outlets: "{arm.statement}"\n\n'
        "Answer each question as yourself. "
        "Reply with one JSON object only, with these keys in this order:\n\n" + "\n".join(questions)
    )
    return Prompt(
        system_prefix=_INSTRUCTIONS,
        system=f"<person>\n{person}\n</person>",
        user=user,
        schema=_schema(keys, order),
        option_order=order,
    )
