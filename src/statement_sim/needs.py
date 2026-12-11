"""What owners still want: a fixed keyword codebook over the `still_want` free text (DECISIONS row 16).

Deterministic on purpose: every label can be traced to one pattern, and the patterns are
tested on hand-written answers. One independent model pass on a sample (`coding_request`,
`parse_coding`) only measures how far these rules can be trusted. Exploratory, after the run.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from statement_sim.llm import CompletionRequest, Effort
from statement_sim.stats import cohen_kappa

Need = Literal["check_unit", "refund_replacement", "timeline", "cause", "other_products", "other"]
NEEDS: tuple[Need, ...] = ("check_unit", "refund_replacement", "timeline", "cause", "other_products", "other")
OTHER: Need = "other"


@dataclass(frozen=True)
class Rule:
    pattern: re.Pattern[str]
    why: str


def _rule(pattern: str, why: str) -> Rule:
    return Rule(re.compile(pattern, re.IGNORECASE), why)


@dataclass(frozen=True)
class CodebookEntry:
    """One need: the plain definition (shown to the model coder too) and the patterns that mark it."""

    definition: str
    rules: tuple[Rule, ...]


# A need is coded when any of its patterns matches. "other" has no patterns: it is coded only
# when none of the five named needs is, so every answer gets at least one label. An answer
# that only grumbles about the company lands in "other": a grumble is not a need.
CODEBOOK: Mapping[Need, CodebookEntry] = {
    "check_unit": CodebookEntry(
        "whether their own unit, model or serial number is affected, or how to check that",
        (
            _rule(
                r"\bserial\b|\bmodel (number|no\b)|\bbatch",
                "serial, model number or batch is how a unit is checked",
            ),
            _rule(r"\bmine\b", "'mine' in these answers is the owner's own unit"),
            _rule(
                r"\bhow (do|can|would|will|should|could) (i|we|you|people|owners) "
                r"(tell|check|know|find out|see|look)|\bhow to (tell|check|know|find out|look)",
                "asks how to tell or check",
            ),
            _rule(r"\bwhich (units?|models?|ones|products?|fryers?)\b", "asks which units are affected"),
            _rule(
                r"\bmy (exact |specific |own )?(unit|model|one|fryer|air fryer)\b.{0,40}"
                r"\b(affected|one of|on the|recall|covered|part of|included)",
                "asks if their unit is affected",
            ),
            _rule(
                r"\b(affected|bad) (ones|units|list)\b|\bon the (affected |recall )?list\b",
                "the list of affected units",
            ),
        ),
    ),
    "refund_replacement": CodebookEntry(
        "a refund, replacement, repair or other compensation",
        (
            _rule(
                r"\brefund|\breplac|\bmoney back\b|\bnew one\b|\brepair|\breimburs|\bcompensat",
                "the remedy words",
            ),
            _rule(
                r"\bexchange\b|\bstore credit\b|\bvoucher|\bcoupon",
                "a remedy the owner may reject, still a remedy",
            ),
        ),
    ),
    "timeline": CodebookEntry(
        "when things will happen or how long they will take (the remedy, the answers, the fix)",
        (
            _rule(
                r"\bhow (long|fast|soon|quickly)\b"
                r"(?! (they|it|the company) (sat|knew|known|waited|took|had|has))"
                r"|\btime ?line\b|\btime ?frame\b",
                "asks how long or how soon; 'how long they sat on it' is about the past",
            ),
            _rule(
                r"\bwhen (will|can|do i|would|they'll|i'll|i can|i will|i get|it will|it'll"
                r"|is it|are they)\b",
                "a future 'when'; 'what they knew and when' is about the past and does not count",
            ),
            _rule(
                r"\bwait(ing)? (forever|around|for weeks|for months|weeks|months)\b"
                r"|\btakes? (a month|months|weeks|forever)\b",
                "worry about delay",
            ),
            _rule(r"\b(fast|quickly|asap|right away|soon as)\b", "wants it fast"),
        ),
    ),
    "cause": CodebookEntry(
        "what went wrong with the product, or why it overheated or caught fire",
        (
            _rule(r"\bcaus(e|ed|es|ing)\b", "cause words ('because' does not match)"),
            _rule(
                r"\b(went|going|go) wrong\b|\bwhat( exactly| actually)?('s| is| was) wrong\b"
                r"|\bwhat happened\b",
                "what went wrong",
            ),
            _rule(
                r"\bwhy (it|they|the|these|this|units?) (overheat|caught|catch|happen|burn|start)",
                "why it overheated; 'why it took fires to speak up' is about the company, not the fault",
            ),
            _rule(r"\b(defect|faulty part|design flaw)", "names a fault"),
        ),
    ),
    "other_products": CodebookEntry(
        "whether other models or products from the brand are safe or affected",
        (
            _rule(
                r"\bother (models?|products?|appliances?|units of|things they (make|sell))\b",
                "other models or products",
            ),
            _rule(r"\b(rest of|anything else) (their|the brand's|they (make|sell))", "the rest of the range"),
        ),
    ),
    "other": CodebookEntry("anything else, only when none of the five needs above is mentioned", ()),
}


def code(text: str) -> frozenset[Need]:
    """The needs one answer mentions; "other" alone if it mentions none of the five."""
    found = frozenset(
        need for need, entry in CODEBOOK.items() if any(r.pattern.search(text) for r in entry.rules)
    )
    return found or frozenset({OTHER})


def shares(codes: Sequence[frozenset[Need]]) -> dict[Need, float]:
    """Share of answers mentioning each need (multi-label, so shares need not sum to 1)."""
    if not codes:
        raise ValueError("shares need at least one coded answer")
    return {need: sum(need in c for c in codes) / len(codes) for need in NEEDS}


def sample_keys(keys: Iterable[str], n: int, rng: np.random.Generator) -> list[str]:
    """`n` distinct keys drawn without replacement from the sorted keys, so the draw is reproducible."""
    pool = sorted(keys)
    return [pool[i] for i in sorted(rng.choice(len(pool), size=n, replace=False))]


# --- the independent model pass --------------------------------------------------------


class NeedLabels(BaseModel):
    """The model coder's reply: one yes/no per need."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    check_unit: bool
    refund_replacement: bool
    timeline: bool
    cause: bool
    other_products: bool
    other: bool

    @property
    def needs(self) -> frozenset[Need]:
        return frozenset(need for need in NEEDS if getattr(self, need))


class ModelCoding(BaseModel):
    """One model-coded answer: one line of `results/raw/needs-check.jsonl`.

    `labels` is None when the reply was not a valid coding or came from another model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str  # the main cell coded, <arm>/<persona>/<call>
    still_want: str
    requested_model: str
    served_model: str
    stop_reason: str | None
    raw_text: str
    labels: NeedLabels | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


_CODER = (
    "You code short answers from a consumer survey for a research study. Each answer is what one "
    "owner of a recalled kitchen appliance still wants to know or get from the company. "
    "Mark each label true if the answer asks for or mentions that thing, false otherwise. "
    "An answer can have several labels.\n\n"
)


def _labels_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {need: {"type": "boolean"} for need in NEEDS},
        "required": list(NEEDS),
        "additionalProperties": False,
    }


def coding_request(text: str, *, model: str, effort: Effort, run: str, arm_id: str) -> CompletionRequest:
    """The request for one answer. The labels' definitions are the codebook's own."""
    definitions = "\n".join(f"- {need}: {CODEBOOK[need].definition}" for need in NEEDS)
    return CompletionRequest(
        model=model,
        system=_CODER + "Labels:\n" + definitions,
        prompt=f"Answer to code:\n<answer>\n{text}\n</answer>",
        max_tokens=1024,
        effort=effort,
        json_schema=_labels_schema(),
        run=run,
        arm_id=arm_id,
    )


def load_codings(path: Path) -> dict[str, ModelCoding]:
    """The model codings stored so far, by key; empty if the file does not exist."""
    if not path.exists():
        return {}
    codings = (
        ModelCoding.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()
    )
    return {c.key: c for c in codings}


def parse_coding(text: str) -> NeedLabels | None:
    try:
        return NeedLabels.model_validate_json(text)
    except ValidationError:
        return None


@dataclass(frozen=True)
class Agreement:
    """One need: rules against the model coder on the same answers."""

    need: Need
    n: int
    rules_yes: int
    model_yes: int
    agreement: float  # share of answers where both say the same
    kappa: float | None  # None when both coders gave the same answer on every case


def agreement(pairs: Sequence[tuple[frozenset[Need], frozenset[Need]]]) -> list[Agreement]:
    """Per need, over (rules, model) label sets for the same answers."""
    out = []
    for need in NEEDS:
        rules = np.array([need in r for r, _ in pairs], dtype=bool)
        model = np.array([need in m for _, m in pairs], dtype=bool)
        out.append(
            Agreement(
                need,
                len(pairs),
                int(rules.sum()),
                int(model.sum()),
                float((rules == model).mean()),
                cohen_kappa(rules, model),
            )
        )
    return out
