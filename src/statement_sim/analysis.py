"""The pre-registered analysis (docs/PREREG.md, "Analysis and rules" 1-8 and "Subgroups").

Pure functions from loaded records to typed results; `scripts/make_results.py` renders them.
The primary outcome is `check_or_contact` (0-100). Every comparison is paired by persona:
a persona whose cell failed, or has not been run yet, is dropped from the comparisons that
need that cell only, and the drops are counted by cause.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from statement_sim.personas import Persona
from statement_sim.runner import Record
from statement_sim.stats import Shift, mean_interval, rank_first, shift_vs_control
from statement_sim.stimulus import Arm

STATEMENTS: tuple[str, ...] = ("S1", "S2", "S3", "S4")
RECALL_STATEMENTS: tuple[str, ...] = tuple(f"{s}-recall" for s in STATEMENTS)
CONTROL = "C0"
SANITY = "N"
N_RESAMPLES = 2000  # PREREG rule 1
NOISE_PERSONAS = tuple(range(30))  # PREREG rule 3: retest personas 0-29
NOISE_PAIRS = len(STATEMENTS) * len(NOISE_PERSONAS)  # 120: fewer and rule 3 makes no final call
MEAN_TOLERANCE, SD_TOLERANCE = 3.0, 2.0  # PREREG rule 6
TRUST_TRADEOFF = 1.0  # PREREG rule 8, points on the 0-10 trust item
INDICATIVE_BELOW = 30  # PREREG subgroups: groups under 30 personas are indicative
FIFTH_BETTER = 0.5  # DECISIONS row 18: points on the 0-10 trust and buy-again items

Stability = Literal["stable", "leaning", "too close to call"]
Item = Literal["check_or_contact", "trust", "buy_again"]
Unit = tuple[int | None, int]  # (persona id, call index); persona None in the no-persona run


def persona_units(persona_ids: Iterable[int]) -> list[Unit]:
    """Each persona's call 0: the unit of every run except retest and no-persona."""
    return [(pid, 0) for pid in persona_ids]


@dataclass(frozen=True)
class Cells:
    """One run's kept records, indexed by (arm id, persona id, call index)."""

    by_cell: Mapping[tuple[str, int | None, int], Record]

    @classmethod
    def of(cls, records: Iterable[Record]) -> "Cells":
        return cls({(r.arm_id, r.persona_id, r.call_index): r for r in records})

    def record(self, arm_id: str, unit: Unit) -> Record | None:
        return self.by_cell.get((arm_id, *unit))

    def value(
        self, arm_id: str, unit: Unit, item: Item = "check_or_contact"
    ) -> int | Literal["failed"] | None:
        """The answer, "failed" if the cell has no valid answer, or None if the cell was never run."""
        record = self.record(arm_id, unit)
        if record is None:
            return None
        if record.answer is None:
            return "failed"
        value: int = getattr(record.answer, item)
        return value


def valid_values(
    cells: Cells, arm_id: str, units: Iterable[Unit], item: Item = "check_or_contact"
) -> np.ndarray:
    """Every valid answer to `item` on one arm over `units`, as floats; failed and unrun cells left out."""
    values = [cells.value(arm_id, unit, item) for unit in units]
    return np.array([v for v in values if isinstance(v, int)], dtype=np.float64)


@dataclass(frozen=True)
class Drops:
    """Personas (or retest pairs) left out of one comparison, by cause."""

    failed: int  # at least one needed cell has no valid answer
    missing: int  # no failure, but at least one needed cell has not been run
    mismatched: int = 0  # rule 3 only: the two calls of a pair were made with different settings


@dataclass(frozen=True)
class _Paired:
    values: np.ndarray  # (n, k): one row per kept persona, one column per arm
    persona_ids: tuple[int, ...]
    drops: Drops


def _paired(
    cells: Cells, arm_ids: Sequence[str], persona_ids: Iterable[int], item: Item = "check_or_contact"
) -> _Paired:
    rows, kept, failed, missing = [], [], 0, 0
    for pid in persona_ids:
        values = [cells.value(arm, (pid, 0), item) for arm in arm_ids]
        if "failed" in values:
            failed += 1
        elif None in values:
            missing += 1
        else:
            rows.append(values)
            kept.append(pid)
    array = np.array(rows, dtype=np.float64).reshape(len(rows), len(arm_ids))
    return _Paired(array, tuple(kept), Drops(failed, missing))


@dataclass(frozen=True)
class ArmMean:
    """One item on one arm, all from the same valid answers: n, mean, SD (ddof=1) and,
    when asked for, a 95% bootstrap interval of the mean."""

    arm_id: str
    n: int
    mean: float | None  # None with no answers
    sd: float | None  # None with fewer than two answers
    interval: Shift | None


def describe(
    cells: Cells,
    arm_id: str,
    units: Iterable[Unit],
    item: Item = "check_or_contact",
    rng: np.random.Generator | None = None,
) -> ArmMean:
    values = valid_values(cells, arm_id, units, item)
    n = int(values.size)
    return ArmMean(
        arm_id,
        n,
        float(values.mean()) if n else None,
        float(values.std(ddof=1)) if n >= 2 else None,
        mean_interval(values, rng, N_RESAMPLES) if n and rng is not None else None,
    )


@dataclass(frozen=True)
class Effect:
    """PREREG rule 1: per persona, arm minus control on the primary."""

    arm_id: str
    n: int
    shift: Shift | None  # None if no persona has both cells
    drops: Drops


def effects_vs_control(
    cells: Cells, persona_ids: Sequence[int], rng: np.random.Generator, arm_ids: Sequence[str] = STATEMENTS
) -> list[Effect]:
    effects = []
    for arm in arm_ids:
        paired = _paired(cells, (arm, CONTROL), persona_ids)
        shift = None
        if paired.persona_ids:
            grid = paired.values[:, :, np.newaxis]
            shift = shift_vs_control(grid, control=1, rng=rng, n_resamples=N_RESAMPLES)[0]
        effects.append(Effect(arm, len(paired.persona_ids), shift, paired.drops))
    return effects


def stability_word(first_share: float) -> Stability:
    """PREREG rule 2 bands for the winner's share of resamples in first place."""
    if first_share >= 0.8:
        return "stable"
    if first_share >= 0.6:
        return "leaning"
    return "too close to call"


@dataclass(frozen=True)
class Ranking:
    """PREREG rule 2 on the personas with all ranked cells (means are over those personas)."""

    order: tuple[str, ...]  # best first; equal means keep arm order
    means: Mapping[str, float]
    first_share: Mapping[str, float]
    winner: str
    runner_up: str
    lead: float
    lead_low: float
    lead_high: float
    stability: Stability
    n: int
    drops: Drops

    @property
    def ties(self) -> tuple[tuple[str, ...], ...]:
        """Groups of arms whose means are equal, in rank order; their order is arm order, not data."""
        groups: list[list[str]] = []
        for arm in self.order:
            if groups and math.isclose(self.means[groups[-1][0]], self.means[arm]):
                groups[-1].append(arm)
            else:
                groups.append([arm])
        return tuple(tuple(g) for g in groups if len(g) > 1)


def rank(
    cells: Cells, arm_ids: Sequence[str], persona_ids: Sequence[int], rng: np.random.Generator
) -> Ranking | None:
    """None if no persona has an answer on every ranked arm."""
    paired = _paired(cells, arm_ids, persona_ids)
    if not paired.persona_ids:
        return None
    check = rank_first(paired.values[:, :, np.newaxis], rng, n_resamples=N_RESAMPLES)
    means = paired.values.mean(axis=0)
    order = tuple(arm_ids[i] for i in np.argsort(-means, kind="stable"))
    winner = arm_ids[check.top_arm]
    return Ranking(
        order=order,
        means={arm: float(m) for arm, m in zip(arm_ids, means, strict=True)},
        first_share={arm: s for arm, s in zip(arm_ids, check.first_share, strict=True)},
        winner=winner,
        runner_up=arm_ids[check.runner_up],
        lead=check.gap,
        lead_low=check.gap_low,
        lead_high=check.gap_high,
        stability=stability_word(check.first_share[check.top_arm]),
        n=len(paired.persona_ids),
        drops=paired.drops,
    )


@dataclass(frozen=True)
class Noise:
    """PREREG rule 3: SD (ddof=1) of retest call 1 minus main call 0, pooled over S1-S4 x personas 0-29."""

    n_pairs: int
    drops: Drops
    sd: float
    threshold: float  # sd / sqrt(2): the noise in one call's score


def _settings(record: Record) -> tuple[str, str, str | None, str, str]:
    return (
        record.prompt_sha256,
        record.requested_model,
        record.effort,
        record.harness_version,
        record.backend_version,
    )


def noise(main: Cells, retest: Cells) -> Noise | None:
    """None with fewer than two usable pairs. A pair whose two calls differ in prompt, model,
    effort, harness or backend version measures that change, not call-to-call noise, so it is dropped."""
    diffs, failed, missing, mismatched = [], 0, 0, 0
    for arm in STATEMENTS:
        for pid in NOISE_PERSONAS:
            later, first = retest.record(arm, (pid, 1)), main.record(arm, (pid, 0))
            if (later is not None and later.answer is None) or (first is not None and first.answer is None):
                failed += 1
            elif later is None or later.answer is None or first is None or first.answer is None:
                missing += 1
            elif _settings(later) != _settings(first):
                mismatched += 1
            else:
                diffs.append(later.answer.check_or_contact - first.answer.check_or_contact)
    if len(diffs) < 2:
        return None
    sd = float(np.std(diffs, ddof=1))
    return Noise(len(diffs), Drops(failed, missing, mismatched), sd, sd / math.sqrt(2))


@dataclass(frozen=True)
class Call:
    """PREREG rules 2 and 3 together: the stability word, overruled if the lead is within the noise."""

    lead: float
    threshold: float
    beats_noise: bool
    word: Stability
    final: bool  # False with fewer than 120 noise pairs: the word is not a final call


def call(ranking: Ranking, noise_: Noise) -> Call:
    beats = ranking.lead > noise_.threshold
    return Call(
        ranking.lead,
        noise_.threshold,
        beats,
        ranking.stability if beats else "too close to call",
        noise_.n_pairs >= NOISE_PAIRS,
    )


def _base(arm_id: str) -> str:
    return arm_id.removesuffix("-recall")


def order_changed(main: Ranking, other: Ranking, arms: Sequence[str] = ("S1", "S2", "S3")) -> bool:
    """PREREG rule 4: does the order of `arms` by mean differ between two rankings of the same statements?

    Recall arm ids count as their base statement ("S1-recall" is S1)."""

    def sub(r: Ranking) -> list[str]:
        return [_base(a) for a in r.order if _base(a) in arms]

    return sub(main) != sub(other)


@dataclass(frozen=True)
class Rewording:
    """PREREG rule 5: the top two from `main`, each reworded once."""

    winner: str
    runner_up: str
    reworded_gap: float | None  # reworded winner minus reworded runner-up, paired; None if no pair
    n: int
    drops: Drops
    threshold: float
    kept_order: bool
    within_noise: bool
    holds: bool


def rewording(
    reworded: Cells,
    main_ranking: Ranking,
    reworded_ids: Mapping[str, str],
    persona_ids: Sequence[int],
    noise_: Noise,
) -> Rewording:
    """`reworded_ids` maps each of main's top two arm ids to its reworded arm id.

    The winner holds if the reworded pair keeps its order, or if the reworded gap
    (whichever way round) is no bigger than the rule 3 noise threshold.
    """
    winner, runner_up = main_ranking.winner, main_ranking.runner_up
    if not {winner, runner_up} <= reworded_ids.keys():
        raise ValueError(
            f"main's top two are {winner} and {runner_up}, but the reworded arms are for "
            f"{', '.join(sorted(reworded_ids))}: rule 5 needs rewordings of main's top two"
        )
    paired = _paired(reworded, (reworded_ids[winner], reworded_ids[runner_up]), persona_ids)
    gap = float((paired.values[:, 0] - paired.values[:, 1]).mean()) if paired.persona_ids else None
    kept = gap is not None and gap > 0
    within = gap is not None and abs(gap) <= noise_.threshold
    return Rewording(
        winner,
        runner_up,
        gap,
        len(paired.persona_ids),
        paired.drops,
        noise_.threshold,
        kept,
        within,
        kept or within,
    )


@dataclass(frozen=True)
class PersonaRow:
    arm_id: str
    main: ArmMean
    no_persona: ArmMean
    mean_diff: float  # no-persona minus main
    sd_diff: float
    mean_over: bool  # |mean_diff| > 3
    sd_over: bool  # |sd_diff| > 2


@dataclass(frozen=True)
class PersonaCheck:
    """PREREG rule 6, in three parts.

    Means and SDs are over every valid answer: personas in main, calls in no-persona."""

    rows: tuple[PersonaRow, ...]
    main_order: tuple[str, ...]  # S1-S4 by mean, best first
    no_persona_order: tuple[str, ...]
    same_ranking: bool
    any_mean_over: bool
    any_sd_over: bool


def personas_matter(
    main: Cells, no_persona: Cells, persona_ids: Sequence[int], no_persona_calls: Sequence[int]
) -> PersonaCheck | None:
    """None if any compared arm lacks two answers in either run."""
    rows = []
    for arm in (*STATEMENTS, CONTROL):
        with_persona = describe(main, arm, persona_units(persona_ids))
        bare = describe(no_persona, arm, [(None, c) for c in no_persona_calls])
        if with_persona.mean is None or with_persona.sd is None or bare.mean is None or bare.sd is None:
            return None
        mean_diff, sd_diff = bare.mean - with_persona.mean, bare.sd - with_persona.sd
        rows.append(
            PersonaRow(
                arm,
                with_persona,
                bare,
                mean_diff,
                sd_diff,
                abs(mean_diff) > MEAN_TOLERANCE,
                abs(sd_diff) > SD_TOLERANCE,
            )
        )

    def order(means: list[float]) -> tuple[str, ...]:
        return tuple(STATEMENTS[i] for i in np.argsort(-np.array(means), kind="stable"))

    statement_rows = rows[: len(STATEMENTS)]
    main_order = order([r.main.mean or 0.0 for r in statement_rows])
    bare_order = order([r.no_persona.mean or 0.0 for r in statement_rows])
    return PersonaCheck(
        tuple(rows),
        main_order,
        bare_order,
        main_order == bare_order,
        any(r.mean_over for r in rows),
        any(r.sd_over for r in rows),
    )


@dataclass(frozen=True)
class Sanity:
    """PREREG rule 7: N has the strictly lowest primary mean of the six arms in main."""

    means: Mapping[str, float]
    lowest: tuple[str, ...]  # every arm at the lowest mean
    passes: bool


def sanity(means: Mapping[str, float]) -> Sanity:
    low = min(means.values())
    lowest = tuple(arm for arm, m in means.items() if math.isclose(m, low))
    return Sanity(means, lowest, lowest == (SANITY,))


@dataclass(frozen=True)
class TrustTradeoff:
    """PREREG rule 8: trust (0-10) of the winner against the runner-up, paired by persona."""

    winner: str
    runner_up: str
    winner_trust: float
    runner_up_trust: float
    trails_by: float  # runner-up minus winner
    n: int
    drops: Drops
    named: bool  # trails by more than 1 point: the recommendation stands and the trade-off is named


def trust_tradeoff(cells: Cells, ranking: Ranking, persona_ids: Sequence[int]) -> TrustTradeoff | None:
    paired = _paired(cells, (ranking.winner, ranking.runner_up), persona_ids, item="trust")
    if not paired.persona_ids:
        return None
    winner_trust, runner_trust = (float(m) for m in paired.values.mean(axis=0))
    trails = runner_trust - winner_trust
    return TrustTradeoff(
        ranking.winner,
        ranking.runner_up,
        winner_trust,
        runner_trust,
        trails,
        len(paired.persona_ids),
        paired.drops,
        trails > TRUST_TRADEOFF,
    )


@dataclass(frozen=True)
class PairedDifference:
    """DECISIONS row 18: one item (0-10) of `arm_id` minus `base_id`, paired by persona.

    `better`: the mean difference is at least 0.5 point and its 95% interval excludes 0."""

    arm_id: str
    base_id: str
    item: Item
    n: int
    drops: Drops
    diff: Shift | None  # None if no persona has both cells
    better: bool


def paired_difference(
    cells: Cells,
    arm_id: str,
    base_id: str,
    persona_ids: Iterable[int],
    item: Item,
    rng: np.random.Generator,
) -> PairedDifference:
    paired = _paired(cells, (arm_id, base_id), persona_ids, item)
    diff = None
    if paired.persona_ids:
        diff = mean_interval(paired.values[:, 0] - paired.values[:, 1], rng, N_RESAMPLES)
    better = diff is not None and diff.mean >= FIFTH_BETTER and diff.low > 0
    return PairedDifference(arm_id, base_id, item, len(paired.persona_ids), paired.drops, diff, better)


@dataclass(frozen=True)
class Subgroup:
    """One side of a split: its persona count and each arm's primary over its valid answers."""

    split: str
    level: str
    n_personas: int
    indicative: bool  # fewer than 30 personas
    means: tuple[ArmMean, ...]


# Age is the RECS respondent's (HHAGE_PUB), the person the persona speaks as; PREREG calls it "householder".
SPLITS: tuple[tuple[str, tuple[str, str]], ...] = (
    ("children at home", ("yes", "no")),
    ("respondent age", ("65+", "under 65")),
    ("trust in big business", ("high", "low")),
)


def _level(split: str, persona: Persona) -> str:
    if split == "children at home":
        return "yes" if persona.household.children > 0 else "no"
    if split == "respondent age":
        return "65+" if persona.household.age >= 65 else "under 65"
    return persona.trust


def subgroups(cells: Cells, personas: Sequence[Persona], arm_ids: Sequence[str]) -> list[Subgroup]:
    out = []
    for split, levels in SPLITS:
        for level in levels:
            ids = [p.persona_id for p in personas if _level(split, p) == level]
            means = tuple(describe(cells, arm, persona_units(ids)) for arm in arm_ids)
            out.append(Subgroup(split, level, len(ids), len(ids) < INDICATIVE_BELOW, means))
    return out


def word_counts(arms: Iterable[Arm]) -> dict[str, int]:
    """Words in each statement, split on whitespace (a hyphenated word counts once)."""
    return {arm.id: len(arm.statement.split()) for arm in arms}
