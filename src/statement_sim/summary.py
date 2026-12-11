"""Per-arm description of one run's kept records: the numbers the pilot reports, with no checks or ranking.

Means and SDs are across personas: each persona's calls in an arm are averaged
first, so a persona with more calls does not count more. In the no-persona
baseline they are across calls.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from statement_sim.responses import Action, Answer, Failure
from statement_sim.runner import Record

# A crude signal, not a measure. These are words a communications reviewer uses to
# grade a statement ("I appreciate the transparency"), which the system prompt names
# as the wrong way to answer; an owner reacting in their own words rarely reaches for
# them. Real people do say some of them, so a count above zero is not proof of a
# PR-voiced answer, and a PR-voiced answer can use none. Matched case-insensitively
# as whole words in `reaction` and `still_want`.
STOCK_PR_PHRASES: tuple[str, ...] = (
    "transparency",
    "transparent",
    "accountability",
    "accountable",
    "take responsibility",
    "taking responsibility",
    "I appreciate",
    "reassuring",
    "proactive",
    "the right thing",
    "step in the right direction",
    "moving forward",
    "going forward",
)
_STOCK = re.compile(r"\b(" + "|".join(re.escape(p) for p in STOCK_PR_PHRASES) + r")\b", re.IGNORECASE)


@dataclass(frozen=True)
class Spread:
    """Mean and sample SD (ddof=1) across personas of each persona's mean answer."""

    mean: float
    sd: float


@dataclass(frozen=True)
class ArmSummary:
    arm_id: str
    n_cells: int
    n_valid: int
    failures: Mapping[Failure, int]
    stop_share: float | None  # among valid answers; None if there are none
    check_or_contact: Spread | None  # None with fewer than two personas answering
    trust: Spread | None
    buy_again: Spread | None
    actions_used: frozenset[Action]
    stock_phrase_answers: int  # valid answers whose free text holds at least one stock phrase
    stock_phrase_hits: int


def stock_phrase_hits(answer: Answer) -> int:
    return len(_STOCK.findall(answer.reaction)) + len(_STOCK.findall(answer.still_want))


def _spread(by_persona: Mapping[int, list[int]]) -> Spread | None:
    if len(by_persona) < 2:
        return None
    means = np.array([np.mean(values) for values in by_persona.values()])
    return Spread(mean=float(means.mean()), sd=float(means.std(ddof=1)))


def _summarise_arm(arm_id: str, records: list[Record]) -> ArmSummary:
    # A no-persona call has no one to average over, so each call is its own unit (negative ids).
    answered = [
        (r.persona_id if r.persona_id is not None else -1 - r.call_index, r.answer)
        for r in records
        if r.answer is not None
    ]
    answers = [answer for _, answer in answered]
    items: dict[str, defaultdict[int, list[int]]] = {
        name: defaultdict(list) for name in ("check_or_contact", "trust", "buy_again")
    }
    for persona_id, answer in answered:
        items["check_or_contact"][persona_id].append(answer.check_or_contact)
        items["trust"][persona_id].append(answer.trust)
        items["buy_again"][persona_id].append(answer.buy_again)
    hits = [stock_phrase_hits(answer) for answer in answers]
    return ArmSummary(
        arm_id=arm_id,
        n_cells=len(records),
        n_valid=len(answers),
        failures=Counter(r.failure for r in records if r.failure is not None),
        stop_share=sum(a.stopped for a in answers) / len(answers) if answers else None,
        check_or_contact=_spread(items["check_or_contact"]),
        trust=_spread(items["trust"]),
        buy_again=_spread(items["buy_again"]),
        actions_used=frozenset(a.action for a in answers),
        stock_phrase_answers=sum(h > 0 for h in hits),
        stock_phrase_hits=sum(hits),
    )


def summarise(records: Iterable[Record]) -> list[ArmSummary]:
    """One summary per arm, in order of first appearance, from one kept record per cell."""
    by_arm: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_arm[record.arm_id].append(record)
    return [_summarise_arm(arm_id, arm_records) for arm_id, arm_records in by_arm.items()]
