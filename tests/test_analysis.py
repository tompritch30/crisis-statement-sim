"""The pre-registered rules on hand-worked examples. Values are check_or_contact (0-100) unless named."""

import math
from pathlib import Path

import numpy as np
import pytest

from statement_sim.analysis import (
    Cells,
    Drops,
    Noise,
    Ranking,
    call,
    describe,
    effects_vs_control,
    noise,
    order_changed,
    paired_difference,
    persona_units,
    personas_matter,
    rank,
    rewording,
    sanity,
    stability_word,
    subgroups,
    trust_tradeoff,
    word_counts,
)
from statement_sim.personas import Persona
from statement_sim.responses import Action, Answer, Failure
from statement_sim.runner import Record
from statement_sim.stimulus import Arm

PERSONAS = Path(__file__).resolve().parents[1] / "data" / "personas.jsonl"
FAILED = -1


def record(
    arm_id: str,
    persona_id: int | None,
    check: int,
    *,
    call_index: int = 0,
    trust: int = 5,
    buy_again: int = 5,
    still_want: str = "Refund.",
) -> Record:
    """`check=FAILED` gives a cell with no valid answer."""
    answer = (
        None
        if check == FAILED
        else Answer(
            action=Action.STOP_UNTIL_NEWS,
            check_or_contact=check,
            trust=trust,
            buy_again=buy_again,
            reaction="Not great.",
            still_want=still_want,
        )
    )
    who = "none" if persona_id is None else persona_id
    return Record(
        key=f"{arm_id}/{who}/{call_index}",
        run="t",
        arm_id=arm_id,
        persona_id=persona_id,
        call_index=call_index,
        attempt=0 if answer else 1,
        option_order=tuple(Action),
        free_text_first=True,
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
        failure=Failure.INVALID if answer is None else None,
        input_tokens=0,
        output_tokens=0,
        cost_usd=None,
    )


def cells(values: dict[str, list[int]], *, call_index: int = 0) -> Cells:
    """Arm id -> one value per persona id 0, 1, 2, ...; FAILED marks a failed cell."""
    return Cells.of(
        record(arm, pid, v, call_index=call_index) for arm, vs in values.items() for pid, v in enumerate(vs)
    )


def rng() -> np.random.Generator:
    return np.random.default_rng(20261211)


# --- rule 1: effects vs the holding statement ---------------------------------------


def test_effect_is_the_mean_per_persona_difference_from_control() -> None:
    data = cells({"C0": [50, 60, 70], "S1": [55, 65, 75], "S4": [50, 70, 90]})
    effects = {e.arm_id: e for e in effects_vs_control(data, [0, 1, 2], rng(), arm_ids=("S1", "S4"))}
    s1, s4 = effects["S1"], effects["S4"]
    assert s1.shift is not None
    assert s4.shift is not None
    # S1 is 5 above C0 for every persona, so every resample gives 5.
    assert (s1.shift.mean, s1.shift.low, s1.shift.high) == pytest.approx((5.0, 5.0, 5.0))
    # S4 differences 0, 10, 20: mean 10, interval inside the range of the differences.
    assert s4.shift.mean == pytest.approx(10.0)
    assert 0.0 <= s4.shift.low < 10.0 < s4.shift.high <= 20.0
    assert s1.n == s4.n == 3


def test_a_failed_or_missing_cell_drops_that_persona_from_that_pair_only() -> None:
    data = cells({"C0": [50, 60, 70, 80], "S1": [51, 61, 71, 81], "S2": [52, FAILED, 72, 82], "S3": [53, 63]})
    effects = {e.arm_id: e for e in effects_vs_control(data, [0, 1, 2, 3], rng(), arm_ids=("S1", "S2", "S3"))}
    assert (effects["S1"].n, effects["S1"].drops.failed, effects["S1"].drops.missing) == (4, 0, 0)
    assert (effects["S2"].n, effects["S2"].drops.failed, effects["S2"].drops.missing) == (3, 1, 0)
    assert (effects["S3"].n, effects["S3"].drops.failed, effects["S3"].drops.missing) == (2, 0, 2)
    assert effects["S2"].shift is not None
    assert effects["S2"].shift.mean == pytest.approx(2.0)


def test_a_failed_control_cell_drops_the_persona_from_every_pair() -> None:
    data = cells({"C0": [50, FAILED], "S1": [55, 65], "S2": [56, 66]})
    effects = effects_vs_control(data, [0, 1], rng(), arm_ids=("S1", "S2"))
    assert [(e.n, e.drops.failed) for e in effects] == [(1, 1), (1, 1)]


# --- rule 2: ranking and stability --------------------------------------------------


def _clear_winner() -> Cells:
    # Persona p adds p to every arm, so S4 leads S1 by exactly 10 for everyone.
    return cells(
        {arm: [base + p for p in range(4)] for arm, base in {"S1": 50, "S2": 40, "S3": 30, "S4": 60}.items()}
    )


def test_an_arm_ahead_for_every_persona_is_first_in_every_resample() -> None:
    ranking = rank(_clear_winner(), ("S1", "S2", "S3", "S4"), [0, 1, 2, 3], rng())
    assert ranking is not None
    assert ranking.order == ("S4", "S1", "S2", "S3")
    assert (ranking.winner, ranking.runner_up) == ("S4", "S1")
    assert ranking.means["S4"] == pytest.approx(61.5)  # 60 + mean(0, 1, 2, 3)
    assert ranking.first_share["S4"] == pytest.approx(1.0)
    assert (ranking.lead, ranking.lead_low, ranking.lead_high) == pytest.approx((10.0, 10.0, 10.0))
    assert ranking.stability == "stable"


def test_tied_arms_split_first_place_and_are_too_close_to_call() -> None:
    data = cells({"S1": [70, 80], "S2": [70, 80], "S3": [10, 20], "S4": [10, 20]})
    ranking = rank(data, ("S1", "S2", "S3", "S4"), [0, 1], rng())
    assert ranking is not None
    assert (ranking.first_share["S1"], ranking.first_share["S2"]) == pytest.approx((0.5, 0.5))
    assert ranking.lead == pytest.approx(0.0)
    assert ranking.stability == "too close to call"


def test_ranking_uses_only_personas_with_every_ranked_cell() -> None:
    data = cells({"S1": [50, 90, 50], "S2": [40, 40, FAILED], "S3": [30, 30, 30], "S4": [20, 20]})
    ranking = rank(data, ("S1", "S2", "S3", "S4"), [0, 1, 2], rng())
    assert ranking is not None
    assert (ranking.n, ranking.drops.failed, ranking.drops.missing) == (2, 1, 0)
    assert ranking.means["S1"] == pytest.approx(70.0)  # personas 0 and 1 only


def test_ranking_with_no_complete_persona_is_none() -> None:
    assert rank(cells({"S1": [50]}), ("S1", "S2"), [0], rng()) is None


@pytest.mark.parametrize(
    ("share", "word"),
    [(1.0, "stable"), (0.8, "stable"), (0.7999, "leaning"), (0.6, "leaning"), (0.5999, "too close to call")],
)
def test_stability_bands_follow_the_prereg(share: float, word: str) -> None:
    assert stability_word(share) == word


# --- rule 3: noise --------------------------------------------------------------------


def test_noise_is_the_pooled_sd_of_retest_minus_main_on_statements_for_personas_0_to_29() -> None:
    main = Cells.of(
        [
            record("S1", 0, 50),
            record("S1", 1, 50),
            record("S2", 0, 50),
            record("S2", 1, 50),
            record("C0", 0, 50),
            record("S1", 30, 50),
            record("S3", 2, 50),
        ]
    )
    retest = Cells.of(
        [
            record("S1", 0, 51, call_index=1),
            record("S1", 1, 49, call_index=1),
            record("S2", 0, 53, call_index=1),
            record("S2", 1, 47, call_index=1),
            # Outside the rule: the control arm and persona 30. Either would inflate the SD.
            record("C0", 0, 99, call_index=1),
            record("S1", 30, 0, call_index=1),
            record("S3", 2, FAILED, call_index=1),
        ]
    )
    result = noise(main, retest)
    assert result is not None
    # Differences 1, -1, 3, -3: mean 0, sum of squares 20, ddof=1 -> variance 20/3.
    assert result.n_pairs == 4
    assert result.sd == pytest.approx(math.sqrt(20 / 3))
    assert result.threshold == pytest.approx(math.sqrt(20 / 3) / math.sqrt(2))
    assert (result.drops.failed, result.drops.missing) == (1, 120 - 4 - 1)


def test_a_noise_pair_made_with_other_settings_is_dropped_as_mismatched() -> None:
    main = Cells.of([record("S1", p, 50) for p in range(3)])
    later = [record("S1", p, 50 + d, call_index=1) for p, d in enumerate([1, -1, 40])]
    # Persona 2's retest call ran on another prompt: its 40-point gap is not call-to-call noise.
    later[2] = later[2].model_copy(update={"prompt_sha256": "other"})
    result = noise(main, Cells.of(later))
    assert result is not None
    assert (result.n_pairs, result.drops.mismatched) == (2, 1)
    assert result.sd == pytest.approx(math.sqrt(2))  # differences 1 and -1


def test_rule_3_makes_no_final_call_with_fewer_than_120_pairs() -> None:
    ranking = rank(_clear_winner(), ("S1", "S2", "S3", "S4"), [0, 1, 2, 3], rng())
    assert ranking is not None
    assert call(ranking, _noise(1.0)).final
    short = Noise(n_pairs=119, drops=Drops(1, 0), sd=1.0, threshold=1.0)
    assert not call(ranking, short).final


def test_noise_needs_two_pairs() -> None:
    main = Cells.of([record("S1", 0, 50)])
    retest = Cells.of([record("S1", 0, 52, call_index=1)])
    assert noise(main, retest) is None


def _noise(threshold: float) -> Noise:
    return Noise(n_pairs=120, drops=_no_drops(), sd=threshold * math.sqrt(2), threshold=threshold)


def _no_drops() -> Drops:
    return Drops(0, 0)


def test_a_stable_lead_within_the_noise_is_too_close_to_call() -> None:
    ranking = rank(_clear_winner(), ("S1", "S2", "S3", "S4"), [0, 1, 2, 3], rng())
    assert ranking is not None
    assert call(ranking, _noise(9.9)).word == "stable"
    within = call(ranking, _noise(10.0))  # the lead must be larger than the threshold
    assert not within.beats_noise
    assert within.word == "too close to call"


# --- rule 4: recall held constant ---------------------------------------------------


def _ranking(means: dict[str, int]) -> Ranking:
    result = rank(cells({arm: [m] for arm, m in means.items()}), tuple(means), [0], rng())
    assert result is not None
    return result


def test_ties_are_reported_in_rank_order() -> None:
    tied = _ranking({"S1-recall": 70, "S2-recall": 80, "S3-recall": 70, "S4-recall": 90})
    assert tied.ties == (("S1-recall", "S3-recall"),)
    assert _ranking({"S1": 70, "S2": 80, "S3": 60, "S4": 90}).ties == ()


def test_order_change_compares_s1_to_s3_only_across_main_and_recall_arm_ids() -> None:
    main = _ranking({"S1": 80, "S2": 70, "S3": 60, "S4": 90})
    s4_moves = _ranking({"S1-recall": 80, "S2-recall": 70, "S3-recall": 60, "S4-recall": 10})
    swapped = _ranking({"S1-recall": 70, "S2-recall": 80, "S3-recall": 60, "S4-recall": 90})
    assert not order_changed(main, s4_moves)
    assert order_changed(main, swapped)


# --- rule 5: rewording --------------------------------------------------------------


@pytest.mark.parametrize(
    ("winner_values", "gap", "holds"),
    [
        ([62, 62], 2.0, True),  # order kept
        ([59, 59], -1.0, True),  # order flipped, but within the noise threshold of 1.5
        ([58, 58], -2.0, False),  # flipped by more than the noise
    ],
)
def test_rewording_holds_if_order_kept_or_gap_within_noise(
    winner_values: list[int], gap: float, holds: bool
) -> None:
    main = _ranking({"S1": 70, "S2": 60, "S3": 50, "S4": 80})
    reworded = cells({"S4-rw": winner_values, "S1-rw": [60, 60]})
    result = rewording(reworded, main, {"S4": "S4-rw", "S1": "S1-rw"}, [0, 1], _noise(1.5))
    assert (result.winner, result.runner_up) == ("S4", "S1")
    assert result.reworded_gap == pytest.approx(gap)
    assert result.holds is holds


def test_rewording_of_other_arms_than_mains_top_two_is_refused() -> None:
    main = _ranking({"S1": 70, "S2": 60, "S3": 50, "S4": 80})
    with pytest.raises(ValueError, match="top two"):
        rewording(cells({"S2-rw": [1]}), main, {"S2": "S2-rw", "S3": "S3-rw"}, [0], _noise(1.5))


# --- rule 6: do the personas matter? ------------------------------------------------


def _bare(values: dict[str, list[int]]) -> Cells:
    return Cells.of(
        record(arm, None, v, call_index=c) for arm, vs in values.items() for c, v in enumerate(vs)
    )


def test_personas_matter_reports_ranking_mean_and_sd_parts() -> None:
    main = cells({"S1": [90] * 4, "S2": [80] * 4, "S3": [70] * 4, "S4": [60] * 4, "C0": [50] * 4})
    bare = _bare(
        {
            "S1": [93] * 4,  # mean 3 above: not more than 3
            "S2": [83, 84, 83, 84],  # mean 3.5 above: over; SD sqrt(1/3)
            "S3": [68, 72, 68, 72],  # same mean; SD sqrt(16/3) = 2.31: over 2
            "S4": [60] * 4,
            "C0": [50] * 4,
        }
    )
    check = personas_matter(main, bare, [0, 1, 2, 3], [0, 1, 2, 3])
    assert check is not None
    rows = {r.arm_id: r for r in check.rows}
    assert rows["S1"].mean_diff == pytest.approx(3.0)
    assert not rows["S1"].mean_over
    assert rows["S2"].mean_diff == pytest.approx(3.5)
    assert rows["S2"].mean_over
    assert not rows["S2"].sd_over
    assert rows["S3"].sd_diff == pytest.approx(math.sqrt(16 / 3))
    assert rows["S3"].sd_over
    assert check.same_ranking
    assert check.any_mean_over
    assert check.any_sd_over


def test_personas_matter_detects_a_changed_ranking() -> None:
    main = cells({"S1": [90, 90], "S2": [80, 80], "S3": [70, 70], "S4": [60, 60], "C0": [50, 50]})
    bare = _bare({"S1": [80, 80], "S2": [90, 90], "S3": [70, 70], "S4": [60, 60], "C0": [50, 50]})
    check = personas_matter(main, bare, [0, 1], [0, 1])
    assert check is not None
    assert check.main_order == ("S1", "S2", "S3", "S4")
    assert check.no_persona_order == ("S2", "S1", "S3", "S4")
    assert not check.same_ranking


# --- rule 7: sanity -----------------------------------------------------------------


def test_sanity_passes_only_when_n_is_strictly_lowest() -> None:
    assert sanity({"S1": 80.0, "C0": 60.0, "N": 40.0}).passes
    assert not sanity({"S1": 80.0, "C0": 30.0, "N": 40.0}).passes
    tied = sanity({"S1": 80.0, "C0": 40.0, "N": 40.0})
    assert not tied.passes
    assert set(tied.lowest) == {"C0", "N"}


# --- rule 8: trust trade-off --------------------------------------------------------


@pytest.mark.parametrize(
    ("winner_trust", "trails_by", "named"),
    [((4, 5), 1.5, True), ((5, 5), 1.0, False), ((5, 6), 0.5, False)],
)
def test_trust_tradeoff_is_named_when_the_winner_trails_by_more_than_one_point(
    winner_trust: tuple[int, int], trails_by: float, named: bool
) -> None:
    main = _ranking({"S1": 70, "S2": 60, "S3": 50, "S4": 80})  # winner S4, runner-up S1
    data = Cells.of(
        [record("S4", p, 80, trust=t) for p, t in enumerate(winner_trust)]
        + [record("S1", p, 70, trust=6) for p in range(2)]
    )
    result = trust_tradeoff(data, main, [0, 1])
    assert result is not None
    assert result.trails_by == pytest.approx(trails_by)
    assert result.named is named


# --- subgroups, per-arm means, word counts ------------------------------------------


def _persona(template: Persona, pid: int, age: int, children: int, trust: str) -> Persona:
    household = template.household.model_copy(update={"age": age, "children": children})
    return template.model_copy(update={"persona_id": pid, "household": household, "trust": trust})


def test_subgroup_means_split_by_children_age_65_and_trust() -> None:
    template = Persona.model_validate_json(PERSONAS.read_text(encoding="utf-8").splitlines()[0])
    people = [
        _persona(template, 0, 70, 0, "high"),
        _persona(template, 1, 30, 2, "low"),
        _persona(template, 2, 66, 1, "high"),
        _persona(template, 3, 65, 0, "low"),
        _persona(template, 4, 40, 0, "low"),
    ]
    data = cells({"S1": [10, 20, 40, 80, FAILED]})
    groups = {(g.split, g.level): g for g in subgroups(data, people, ("S1",))}

    def mean_n(split: str, level: str) -> tuple[float | None, int, int]:
        group = groups[(split, level)]
        return group.means[0].mean, group.means[0].n, group.n_personas

    assert mean_n("children at home", "yes") == pytest.approx((30.0, 2, 2))
    assert mean_n("children at home", "no") == pytest.approx((45.0, 2, 3))  # persona 4 failed
    assert mean_n("respondent age", "65+") == pytest.approx((130 / 3, 3, 3))
    assert mean_n("respondent age", "under 65") == pytest.approx((20.0, 1, 2))
    assert mean_n("trust in big business", "high") == pytest.approx((25.0, 2, 2))
    assert mean_n("trust in big business", "low") == pytest.approx((50.0, 2, 3))
    assert all(g.indicative for g in groups.values())


def test_describe_takes_n_mean_sd_and_interval_from_the_same_valid_answers() -> None:
    data = cells({"S1": [50, 54, FAILED], "S2": [0, 100]})
    units = persona_units([0, 1, 2])
    s1 = describe(data, "S1", units, rng=rng())
    # 50 and 54: mean 52, SD sqrt(8) (ddof=1); the failed cell is in none of them.
    assert (s1.n, s1.mean, s1.sd) == pytest.approx((2, 52.0, math.sqrt(8)))
    assert s1.interval is not None
    assert s1.interval.mean == pytest.approx(52.0)
    assert 50.0 <= s1.interval.low <= s1.interval.high <= 54.0
    assert describe(data, "S2", units).interval is None  # no rng, no interval
    s3 = describe(data, "S3", units, rng=rng())
    assert (s3.n, s3.mean, s3.sd, s3.interval) == (0, None, None, None)


def test_describe_counts_no_persona_calls_as_units() -> None:
    bare = Cells.of(record("C0", None, v, call_index=c) for c, v in enumerate([40, 44, 48]))
    stats = describe(bare, "C0", [(None, c) for c in range(3)])
    assert (stats.n, stats.mean, stats.sd) == pytest.approx((3, 44.0, 4.0))


def test_word_counts_split_on_whitespace() -> None:
    arms = [Arm("X", "One two, three-four  five."), Arm("Y", "We're here.")]
    assert word_counts(arms) == {"X": 4, "Y": 2}


# --- DECISIONS row 18: the fifth statement against S4, paired ---------------------------


def _fifth(diffs: list[int]) -> Cells:
    """S4 trust 4 for every persona; S5 trust 4 + diff."""
    records = [record("S4", p, 70, trust=4) for p in range(len(diffs))]
    records += [record("S5", p, 70, trust=4 + d) for p, d in enumerate(diffs)]
    return Cells.of(records)


def test_s5_counts_as_better_at_exactly_half_a_point_with_an_interval_above_zero() -> None:
    # 50 personas +1, 50 personas 0: mean 0.5; a resample mean of 0 needs 100 draws from one half.
    result = paired_difference(_fifth([1] * 50 + [0] * 50), "S5", "S4", range(100), "trust", rng())
    assert result.n == 100
    assert result.diff is not None
    assert result.diff.mean == pytest.approx(0.5)
    assert result.diff.low > 0
    assert result.better


def test_s5_is_not_better_just_under_half_a_point() -> None:
    result = paired_difference(_fifth([1] * 49 + [0] * 51), "S5", "S4", range(100), "trust", rng())
    assert result.diff is not None
    assert result.diff.mean == pytest.approx(0.49)
    assert result.diff.low > 0
    assert not result.better


def test_s5_is_not_better_when_its_interval_reaches_zero() -> None:
    # Mean (4 - 1 - 1 + 0) / 4 = 0.5, but resamples of mostly -1s go below zero.
    result = paired_difference(_fifth([4, -1, -1, 0]), "S5", "S4", range(4), "trust", rng())
    assert result.diff is not None
    assert result.diff.mean == pytest.approx(0.5)
    assert result.diff.low < 0
    assert not result.better


def test_the_fifth_comparison_drops_a_persona_with_a_failed_cell_and_reads_the_named_item() -> None:
    records = [record("S4", p, 70, buy_again=2) for p in range(3)]
    records += [record("S5", 0, 70, buy_again=5), record("S5", 1, FAILED), record("S5", 2, 70, buy_again=3)]
    result = paired_difference(Cells.of(records), "S5", "S4", range(3), "buy_again", rng())
    assert (result.n, result.drops) == (2, Drops(failed=1, missing=0))
    assert result.diff is not None
    assert result.diff.mean == pytest.approx(2.0)  # (3 + 1) / 2
