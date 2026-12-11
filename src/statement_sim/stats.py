"""Confidence checks on a score grid of shape (persona, arm, repeat).

Personas are the unit of resampling: repeats of one persona are not
independent evidence, so every bootstrap draws persona ids with replacement
and keeps all of a drawn persona's repeats. With the same number of repeats
per persona that is identical to resampling per-persona means, which is how
it is computed here.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Scores = NDArray[np.float64]


@dataclass(frozen=True)
class RankCheck:
    """How often each arm comes first across persona resamples, and the gap between the top two.

    `top_arm` and `runner_up` are fixed from the observed data; `gap` is their
    observed mean difference and `gap_low`/`gap_high` its percentile interval.
    """

    first_share: tuple[float, ...]
    top_arm: int
    runner_up: int
    gap: float
    gap_low: float
    gap_high: float


@dataclass(frozen=True)
class Shift:
    """A mean with a percentile bootstrap interval over persona resamples: of an arm's
    per-persona difference from the control (`shift_vs_control`), or of one score per persona
    (`mean_interval`)."""

    mean: float
    low: float
    high: float


def _check(scores: Scores) -> None:
    if scores.ndim != 3:
        raise ValueError(f"scores must be 3-D (persona, arm, repeat), got shape {scores.shape}")
    if 0 in scores.shape:
        raise ValueError(f"scores must have at least one persona, arm and repeat, got shape {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite; drop or impute missing answers before the checks")


def _resampled_means(persona_values: Scores, rng: np.random.Generator, n_resamples: int) -> Scores:
    """Mean over a persona resample, per resample: (n_resamples, *persona_values.shape[1:])."""
    n_personas = persona_values.shape[0]
    picks = rng.integers(0, n_personas, size=(n_resamples, n_personas))
    means: Scores = persona_values[picks].mean(axis=1)
    return means


def _interval(samples: Scores, ci: float) -> tuple[float, float]:
    tail = (1.0 - ci) / 2.0 * 100.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return float(low), float(high)


def rank_first(
    scores: Scores, rng: np.random.Generator, n_resamples: int = 4000, ci: float = 0.95
) -> RankCheck:
    """Clustered bootstrap over personas: share of resamples each arm ranks first (ties split evenly)."""
    _check(scores)
    if scores.shape[1] < 2:
        raise ValueError("scores must have at least two arms to rank")
    persona_means = scores.mean(axis=2)
    observed = persona_means.mean(axis=0)
    # Stable sort so equal observed means keep arm order: the report must not flip between runs.
    order = np.argsort(-observed, kind="stable")
    top, second = int(order[0]), int(order[1])

    boot = _resampled_means(persona_means, rng, n_resamples)
    is_max = np.isclose(boot, boot.max(axis=1, keepdims=True))
    first_share = (is_max / is_max.sum(axis=1, keepdims=True)).mean(axis=0)
    gap_low, gap_high = _interval(boot[:, top] - boot[:, second], ci)
    return RankCheck(
        first_share=tuple(float(s) for s in first_share),
        top_arm=top,
        runner_up=second,
        gap=float(observed[top] - observed[second]),
        gap_low=gap_low,
        gap_high=gap_high,
    )


def shift_vs_control(
    scores: Scores, control: int, rng: np.random.Generator, n_resamples: int = 4000, ci: float = 0.95
) -> list[Shift]:
    """Per arm: mean over personas of (arm - control), each persona's repeats averaged first."""
    _check(scores)
    if not 0 <= control < scores.shape[1]:
        raise ValueError(f"control arm {control} is out of range for {scores.shape[1]} arms")
    persona_means = scores.mean(axis=2)
    diffs = persona_means - persona_means[:, [control]]
    boot = _resampled_means(diffs, rng, n_resamples)
    shifts = []
    for arm in range(scores.shape[1]):
        low, high = _interval(boot[:, arm], ci)
        shifts.append(Shift(mean=float(diffs[:, arm].mean()), low=low, high=high))
    return shifts


def mean_interval(
    values: Scores, rng: np.random.Generator, n_resamples: int = 4000, ci: float = 0.95
) -> Shift:
    """Mean of one score per persona, with a percentile bootstrap interval over persona resamples."""
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"values must be a non-empty finite 1-D array, got shape {values.shape}")
    low, high = _interval(_resampled_means(values, rng, n_resamples), ci)
    return Shift(mean=float(values.mean()), low=low, high=high)


def cohen_kappa(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float | None:
    """Cohen's kappa for two coders' yes/no labels on the same items: (observed - chance) / (1 - chance).

    Chance agreement comes from each coder's own yes rate. It is 1 exactly when both coders give
    the same answer on every case, where kappa is undefined, so we return None rather then a number.
    """
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"kappa needs two equal, non-empty 1-D label arrays, got {a.shape} and {b.shape}")
    if np.unique(np.concatenate([a, b])).size == 1:
        return None
    observed = float((a == b).mean())
    yes_a, yes_b = float(a.mean()), float(b.mean())
    chance = yes_a * yes_b + (1 - yes_a) * (1 - yes_b)
    return (observed - chance) / (1 - chance)


def answer_spread(scores: Scores) -> Scores:
    """Per arm: sample SD (ddof=1) across personas of each persona's mean answer.

    High spread means the audience splits on that arm even if its mean looks fine.
    """
    _check(scores)
    if scores.shape[0] < 2:
        raise ValueError("answer spread needs at least two personas")
    spread: Scores = scores.mean(axis=2).std(axis=0, ddof=1)
    return spread


def repeat_agreement(scores: Scores, tolerance: float) -> float:
    """Share of (persona, arm) cells whose repeats all lie within `tolerance` of each other."""
    _check(scores)
    if scores.shape[2] < 2:
        raise ValueError("repeat agreement needs at least two repeats per persona and arm")
    cell_range = scores.max(axis=2) - scores.min(axis=2)
    return float((cell_range <= tolerance).mean())
