"""The analysis as pure functions over one table of scored valid answers.

Personas are the unit of resampling: a persona's repeated calls are not independent evidence,
so every interval resamples persona ids with replacement (percentile bootstrap), after each
persona's calls are averaged.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from statement_sim.config import Index, Question
from statement_sim.personas import Persona
from statement_sim.prompt import Answer
from statement_sim.run import Record


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int


def scores(answer: Answer, questions: Sequence[Question], index: Index) -> dict[str, float]:
    """Each choice item as its option's position in study.toml (0 = first listed), whatever order the
    prompt showed, and the index: the weighted mean of its items' scores, each over its top score, x 100."""
    options = {q.key: q.options for q in questions if q.kind == "choice"}
    out = {k: float(o.index(answer[k])) for k, o in options.items()}
    total = sum(w * out[k] / (len(options[k]) - 1) for k, w in index.weights.items())
    return {**out, index.key: 100 * total / sum(index.weights.values())}


def table(
    records: Sequence[Record], personas: Sequence[Persona], questions: Sequence[Question], index: Index
) -> pd.DataFrame:
    """One row per valid answer, scored (`scores`), with the persona's attributes (attitudes, match levels, placebo)."""
    columns = ["run", "model", "arm", "persona_id", "call", "mode"]
    items = [*(q.key for q in questions if q.kind == "choice"), index.key]
    rows = [
        {**{c: getattr(r, c) for c in columns}, **scores(r.answer, questions, index)}
        for r in records
        if r.answer is not None
    ]
    attrs = pd.DataFrame([{"persona_id": p.persona_id, **p.attitudes, **p.household.levels} for p in personas])
    attrs = attrs.add_prefix("p_").rename(columns={"p_persona_id": "persona_id"})
    attrs["placebo"] = [p.placebo for p in personas]
    return pd.DataFrame(rows, columns=[*columns, *items]).merge(attrs, on="persona_id", how="left")


def _boot(values: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Means over `n` resamples of the rows (personas): shape (n, *values.shape[1:])."""
    picks = rng.integers(0, len(values), size=(n, len(values)))
    means: np.ndarray = values[picks].mean(axis=1)
    return means


def interval(values: np.ndarray, rng: np.random.Generator, n: int) -> Interval:
    """Mean of one value per persona with a 95% percentile bootstrap interval."""
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return Interval(np.nan, np.nan, np.nan, 0)
    low, high = np.percentile(_boot(values, rng, n), [2.5, 97.5])
    return Interval(float(values.mean()), float(low), float(high), len(values))


def gap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n: int) -> Interval:
    """mean(a) - mean(b) for two independent groups of personas, each resampled within itself."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return Interval(np.nan, np.nan, np.nan, 0)
    low, high = np.percentile(_boot(a, rng, n) - _boot(b, rng, n), [2.5, 97.5])
    return Interval(float(a.mean() - b.mean()), float(low), float(high), len(a) + len(b))


def per_persona(df: pd.DataFrame, item: str) -> pd.DataFrame:
    """Persona x arm table of each persona's mean over its calls."""
    return df.pivot_table(index="persona_id", columns="arm", values=item, aggfunc="mean")


def arm_means(df: pd.DataFrame, item: str, rng: np.random.Generator, n: int) -> dict[str, Interval]:
    wide = per_persona(df, item)
    return {str(arm): interval(wide[arm].to_numpy(dtype=float), rng, n) for arm in wide.columns}


def paired(df: pd.DataFrame, item: str, a: str, b: str, rng: np.random.Generator, n: int) -> Interval:
    """a minus b within persona (calls averaged first)."""
    wide = per_persona(df, item)
    return interval((wide[a] - wide[b]).to_numpy(dtype=float), rng, n)


def versus(df: pd.DataFrame, item: str, control: str, rng: np.random.Generator, n: int) -> dict[str, Interval]:
    """Each arm minus the control, paired within persona."""
    return {str(arm): paired(df, item, str(arm), control, rng, n) for arm in sorted(set(df["arm"]) - {control})}


def noise(df: pd.DataFrame, item: str) -> float:
    """Noise in one call's score: SD (ddof=1) of call 1 minus call 0, pooled over persona x arm, / sqrt 2."""
    wide = df.pivot_table(index=["persona_id", "arm"], columns="call", values=item)
    if not {0, 1} <= set(wide.columns):
        return float("nan")
    diffs = (wide[1] - wide[0]).dropna()
    return float(diffs.std(ddof=1) / np.sqrt(2)) if len(diffs) > 1 else float("nan")


def slope(df: pd.DataFrame, item: str, a: str, b: str, by: str, rng: np.random.Generator, n: int) -> Interval:
    """Least-squares slope of the per-persona contrast a - b (calls averaged) on attribute `by`,
    with a 95% persona-bootstrap interval."""
    wide = per_persona(df, item)
    code = df.drop_duplicates("persona_id").set_index("persona_id")[by].reindex(wide.index)
    xy = np.column_stack([code.to_numpy(float), (wide[a] - wide[b]).to_numpy(float)])
    xy = xy[~np.isnan(xy).any(axis=1)]
    if len(xy) < 3:
        return Interval(np.nan, np.nan, np.nan, len(xy))

    def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - x.mean(axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out: np.ndarray = (dx * (y - y.mean(axis=-1, keepdims=True))).sum(axis=-1) / (dx**2).sum(axis=-1)
        return out

    picks = rng.integers(0, len(xy), size=(n, len(xy)))
    low, high = np.nanpercentile(fit(xy[picks, 0], xy[picks, 1]), [2.5, 97.5])
    return Interval(float(fit(xy[:, 0], xy[:, 1])), float(low), float(high), len(xy))


def r_squared(y: np.ndarray, x: pd.DataFrame) -> float:
    design = np.column_stack([np.ones(len(y)), pd.get_dummies(x.astype(str), drop_first=True).to_numpy(float)])
    fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - fitted) ** 2).sum() / total) if total > 0 else float("nan")


def variance_share(
    df: pd.DataFrame, item: str, fields: Sequence[str], base: Sequence[str], rng: np.random.Generator, shuffles: int
) -> dict[str, float]:
    """PREREG-v2 rule 5: R² of each persona x arm mean (calls averaged, centred on the arm's mean)
    on the persona `fields` (as categories), against a control that reassigns whole personas' fields
    at random `shuffles` times. Also: the persona-id R² (the most any persona fields could explain)
    and the R² the fields add beyond `base`."""
    means = df.groupby(["persona_id", "arm"])[item].mean()
    y = (means - means.groupby(level="arm").transform("mean")).to_numpy(dtype=float)
    ids = means.index.get_level_values("persona_id")
    by_persona = df.drop_duplicates("persona_id").set_index("persona_id")

    def fit(cols: Sequence[str], table: pd.DataFrame = by_persona) -> float:
        return r_squared(y, table.loc[ids, list(cols)].reset_index(drop=True))

    observed = fit(fields)
    null = [fit(fields, by_persona.set_axis(rng.permutation(by_persona.index))) for _ in range(shuffles)]
    return {
        "r2": observed,
        "shuffled_mean": float(np.mean(null)),
        "shuffled_p95": float(np.percentile(null, 95)),
        "r2_minus_shuffled_mean": observed - float(np.mean(null)),
        "persona_id_ceiling": r_squared(y, pd.DataFrame({"id": ids})),
        "added_beyond_base": observed - fit(base),
    }


def spread(df: pd.DataFrame, item: str, arms: Sequence[str]) -> float:
    """SD across personas of call-0 answers, averaged over `arms` (personas who answered all of them)."""
    wide = df[df["call"] == 0].pivot_table(index="persona_id", columns="arm", values=item)[list(arms)].dropna()
    return float(wide.std(ddof=1).mean())


def placebo(with_line: pd.DataFrame, main: pd.DataFrame, item: str, rng: np.random.Generator, n: int) -> Interval:
    """Effect of the placebo line as a difference in differences on call 0.

    Per persona: placebo-run answer minus main-run answer, averaged over the placebo arms. The
    effect is that change for personas shown the line minus the change for those not shown it,
    so drift between the two runs cancels.
    """
    arms = sorted(with_line["arm"].unique())
    run, base = (d[(d["call"] == 0) & d["arm"].isin(arms)] for d in (with_line, main))
    change = (per_persona(run, item) - per_persona(base, item)).mean(axis=1)
    shown = run.drop_duplicates("persona_id").set_index("persona_id")["placebo"].reindex(change.index).astype(bool)
    return gap(change[shown].to_numpy(float), change[~shown].to_numpy(float), rng, n)


def ranking(df: pd.DataFrame, item: str) -> list[tuple[str, float]]:
    means = per_persona(df, item).mean().sort_values(ascending=False, kind="stable")
    return [(str(arm), float(m)) for arm, m in means.items()]


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b (ties corrected) between two score vectors over the same arms."""
    concordant = discordant = ties_x = ties_y = 0
    for i, j in combinations(range(len(x)), 2):
        s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
        concordant += s > 0
        discordant += s < 0
        ties_x += x[i] == x[j]
        ties_y += y[i] == y[j]
    pairs = len(x) * (len(x) - 1) // 2
    denominator = np.sqrt((pairs - ties_x) * (pairs - ties_y))
    return float((concordant - discordant) / denominator) if denominator else float("nan")


def cross_model(df: pd.DataFrame, item: str, reference: str) -> dict[str, dict[str, object]]:
    """Per other model: Kendall tau of its call-0 arm means against `reference`'s, over the arms
    both have, and whether its top arm is the reference's."""
    means = df[df["call"] == 0].pivot_table(index="arm", columns="model", values=item).dropna()
    if reference not in means:
        return {}
    top = means[reference].idxmax()
    return {
        str(m): {
            "arms": len(means),
            "kendall_tau": kendall_tau(list(means[reference]), list(means[m])),
            "top_arm": str(means[m].idxmax()),
            "top_matches": bool(means[m].idxmax() == top),
        }
        for m in means.columns
        if m != reference
    }
