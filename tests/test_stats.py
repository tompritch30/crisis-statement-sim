"""Confidence checks on hand-worked examples. Scores are (persona, arm, repeat)."""

import numpy as np
import pytest

from statement_sim.stats import (
    answer_spread,
    cohen_kappa,
    mean_interval,
    rank_first,
    repeat_agreement,
    shift_vs_control,
)


def grid(rows: list[list[list[float]]]) -> np.ndarray:
    return np.array(rows, dtype=np.float64)


def rng() -> np.random.Generator:
    return np.random.default_rng(20261211)


# --- rank_first ----------------------------------------------------------------


def test_an_arm_better_for_every_persona_always_ranks_first() -> None:
    # Arm 1 is exactly 1 above arm 0 for each persona, so every resample agrees.
    scores = grid([[[2.0], [3.0]], [[5.0], [6.0]], [[1.0], [2.0]]])
    check = rank_first(scores, rng())
    assert check.first_share == pytest.approx((0.0, 1.0))
    assert (check.top_arm, check.runner_up) == (1, 0)
    assert check.gap == pytest.approx(1.0)
    assert (check.gap_low, check.gap_high) == pytest.approx((1.0, 1.0))


def test_rank_share_matches_the_enumerated_resamples() -> None:
    # Arm A per persona [0, 3], arm B [1, 1]. The four equally likely resamples give
    # A means 0, 1.5, 1.5, 3 against B's 1: A first in 3 of 4. Gaps: -1, .5, .5, 2.
    scores = grid([[[0.0], [1.0]], [[3.0], [1.0]]])
    check = rank_first(scores, rng(), n_resamples=8000)
    assert check.first_share == pytest.approx((0.75, 0.25), abs=0.02)
    assert (check.top_arm, check.runner_up) == (0, 1)
    assert check.gap == pytest.approx(0.5)
    assert (check.gap_low, check.gap_high) == pytest.approx((-1.0, 2.0))


def test_tied_arms_split_first_place() -> None:
    scores = grid([[[1.0], [1.0]], [[4.0], [4.0]]])
    assert rank_first(scores, rng()).first_share == pytest.approx((0.5, 0.5))


def test_bootstrap_resamples_personas_not_individual_repeats() -> None:
    # One persona: resampling personas can only ever redraw it, so there is no
    # uncertainty to report. Resampling repeats would wrongly let B win sometimes.
    scores = grid([[[0.0, 12.0], [4.0, 6.0]]])
    check = rank_first(scores, rng())
    assert check.first_share == pytest.approx((1.0, 0.0))
    assert (check.gap_low, check.gap_high) == pytest.approx((1.0, 1.0))


def test_same_seed_gives_the_same_answer() -> None:
    scores = np.random.default_rng(1).normal(size=(30, 4, 3))
    assert rank_first(scores, rng()) == rank_first(scores, rng())


# --- shift_vs_control ----------------------------------------------------------


def test_shift_is_the_mean_per_persona_difference_with_its_bootstrap_ci() -> None:
    # Arm 1 minus control (arm 0) per persona: 0 and 4. Resampled means: 0, 2, 2, 4.
    scores = grid([[[1.0], [1.0]], [[1.0], [5.0]]])
    shifts = shift_vs_control(scores, control=0, rng=rng(), n_resamples=8000)
    assert shifts[1].mean == pytest.approx(2.0)
    assert (shifts[1].low, shifts[1].high) == pytest.approx((0.0, 4.0))
    assert (shifts[0].mean, shifts[0].low, shifts[0].high) == (0.0, 0.0, 0.0)


def test_shift_averages_repeats_before_differencing() -> None:
    scores = grid([[[0.0, 0.0], [1.0, 3.0]], [[2.0, 2.0], [4.0, 4.0]]])
    assert shift_vs_control(scores, control=0, rng=rng())[1].mean == pytest.approx(2.0)


def test_shift_rejects_a_control_arm_that_does_not_exist() -> None:
    with pytest.raises(ValueError, match="control"):
        shift_vs_control(grid([[[1.0], [2.0]]]), control=2, rng=rng())


# --- answer_spread -------------------------------------------------------------


def test_spread_is_the_sd_of_persona_means_per_arm() -> None:
    # Arm 0 persona means 1, 2, 3 -> sample SD 1. Arm 1 is the same for everyone -> 0.
    scores = grid([[[0.0, 2.0], [5.0, 5.0]], [[2.0, 2.0], [5.0, 5.0]], [[2.0, 4.0], [5.0, 5.0]]])
    assert answer_spread(scores) == pytest.approx([1.0, 0.0])


# --- repeat_agreement ----------------------------------------------------------


def test_repeat_agreement_counts_cells_whose_repeats_fall_within_tolerance() -> None:
    # Cell ranges: 0, 1, 4, 0.5.
    scores = grid([[[3.0, 3.0], [3.0, 4.0]], [[1.0, 5.0], [2.0, 2.5]]])
    assert repeat_agreement(scores, tolerance=1.0) == pytest.approx(0.75)
    assert repeat_agreement(scores, tolerance=0.0) == pytest.approx(0.25)


def test_repeat_agreement_needs_at_least_two_repeats() -> None:
    with pytest.raises(ValueError, match="repeats"):
        repeat_agreement(grid([[[1.0], [2.0]]]), tolerance=0.5)


# --- input checks shared by every function --------------------------------------


@pytest.mark.parametrize(
    "bad",
    [np.ones((3, 2)), np.array([[[1.0, np.nan], [1.0, 2.0]]]), np.ones((0, 2, 1)), np.ones((3, 1, 1))],
)
def test_malformed_score_grids_are_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="scores"):
        rank_first(bad, rng())


# --- mean_interval ---------------------------------------------------------------


def test_mean_interval_of_equal_scores_has_no_width() -> None:
    estimate = mean_interval(np.array([70.0, 70.0, 70.0]), rng())
    assert (estimate.mean, estimate.low, estimate.high) == pytest.approx((70.0, 70.0, 70.0))


def test_mean_interval_matches_the_enumerated_resamples() -> None:
    # Scores [0, 2]: resample means 0, 1, 1, 2 with chances 1/4, 1/2, 1/4,
    # so the 2.5th and 97.5th percentiles are 0 and 2.
    estimate = mean_interval(np.array([0.0, 2.0]), rng(), n_resamples=8000)
    assert (estimate.mean, estimate.low, estimate.high) == pytest.approx((1.0, 0.0, 2.0))


def test_mean_interval_rejects_missing_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        mean_interval(np.array([1.0, np.nan]), rng())


# --- cohen_kappa ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        # Agree 3/4; yes rates .5 and .25, chance .5*.25 + .5*.75 = .5; (.75 - .5) / .5.
        ([1, 1, 0, 0], [1, 0, 0, 0], 0.5),
        # Never agree, chance .5: (0 - .5) / .5.
        ([1, 0], [0, 1], -1.0),
        ([1, 0, 1], [1, 0, 1], 1.0),
        # Agree 4/6; yes rates 3/6 and 3/6, chance .5; (2/3 - .5) / .5 = 1/3.
        ([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0], 1 / 3),
        # One coder constant: agree 2/4; chance 1*.5 + 0*.5 = .5; (.5 - .5) / .5 = 0.
        ([1, 1, 1, 1], [1, 0, 1, 0], 0.0),
        # Opposite constants: agree 0; chance 1*0 + 0*1 = 0; (0 - 0) / 1 = 0.
        ([1, 1, 1], [0, 0, 0], 0.0),
    ],
)
def test_kappa_matches_hand_worked_values(a: list[int], b: list[int], expected: float) -> None:
    kappa = cohen_kappa(np.array(a, dtype=bool), np.array(b, dtype=bool))
    assert kappa == pytest.approx(expected)


@pytest.mark.parametrize("value", [True, False])
def test_kappa_is_undefined_when_both_coders_give_the_same_answer_on_every_case(value: bool) -> None:
    labels = np.full(5, value, dtype=bool)
    assert cohen_kappa(labels, labels.copy()) is None


def test_kappa_refuses_unequal_label_arrays() -> None:
    with pytest.raises(ValueError, match="equal"):
        cohen_kappa(np.ones(3, dtype=bool), np.ones(4, dtype=bool))
