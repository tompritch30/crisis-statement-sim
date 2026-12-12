from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import pytest

from statement_sim import analysis as an
from statement_sim.config import Config

RNG = np.random.default_rng(7)


def frame(rows: Sequence[tuple[str, int, int, float]], **attrs: Mapping[int, object]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["arm", "persona_id", "call", "y"]).assign(model="m:x", run="main")
    return df.assign(**{name: df["persona_id"].map(by_persona) for name, by_persona in attrs.items()})


def test_items_score_by_option_position_and_the_index_is_their_weighted_share_of_the_top(real_cfg: Config) -> None:
    answer: dict[str, int | str] = {"reaction": "Ugh.", "action": "Get rid of it", "check": "Probably will"}
    answer |= {"contact": "Definitely not", "trust": "A little", "buy_again": "Definitely would", "still_want": "?"}
    out = an.scores(answer, real_cfg.questions, real_cfg.analysis.index)
    assert out == {
        "action": 4,
        "check": 3,
        "contact": 0,
        "trust": 1,
        "buy_again": 4,
        "action_index": pytest.approx(175 / 3),
    }
    tilted = real_cfg.analysis.index.model_copy(update={"weights": {"check": 2, "contact": 1, "action": 1}})
    assert an.scores(answer, real_cfg.questions, tilted)["action_index"] == pytest.approx(100 * (1.5 + 0 + 1) / 4)


def test_paired_effects_and_arm_means_average_calls_within_persona_first() -> None:
    df = frame([("C0", 0, 0, 50), ("C0", 0, 1, 52), ("S4", 0, 0, 60), ("C0", 1, 0, 70), ("S4", 1, 0, 74)])
    assert an.versus(df, "y", "C0", RNG, 200)["S4"].mean == pytest.approx(((60 - 51) + (74 - 70)) / 2)
    assert an.arm_means(df, "y", RNG, 200)["C0"].mean == pytest.approx((51 + 70) / 2)


def test_noise_is_the_sd_of_call_differences_over_root_two() -> None:
    rows = [
        ("S1", p, c, y) for p, (a, b) in enumerate([(10, 11), (10, 9), (10, 13), (10, 7)]) for c, y in ((0, a), (1, b))
    ]
    assert an.noise(frame(rows), "y") == pytest.approx(np.sqrt(20 / 3) / np.sqrt(2))
    assert np.isnan(an.noise(frame([("S1", 0, 0, 1.0)]), "y"))


def test_slope_regresses_each_personas_contrast_on_the_code() -> None:
    code = {p: 1 + p % 3 for p in range(9)}  # contrast S4 - S1 = 20, 15, 10 at codes 1, 2, 3
    rows = [(arm, p, c, y) for p in range(9) for c in (0, 1) for arm, y in (("S4", 85 - 5 * code[p]), ("S1", 60))]
    out = an.slope(frame(rows, conbus=code), "y", "S4", "S1", "conbus", RNG, 200)
    assert out.n == 9
    assert [out.mean, out.low, out.high] == pytest.approx([-5.0] * 3)  # exact fit: every resample agrees


def test_variance_share_is_near_one_when_an_attribute_sets_the_answer_and_the_shuffle_is_not() -> None:
    level = {p: p % 3 for p in range(30)}
    rows = [(arm, p, 0, 10 * level[p] + (arm == "S4") * 5) for p in range(30) for arm in ("S1", "S4")]
    noise = {p: (p * 7) % 5 for p in range(30)}  # a second field that explains nothing on its own
    share = an.variance_share(frame(rows, conbus=level, other=noise), "y", ["conbus", "other"], ["other"], RNG, 50)
    assert share["r2"] == pytest.approx(1.0)
    assert share["persona_id_ceiling"] == pytest.approx(1.0)
    assert share["shuffled_mean"] < 0.5 < share["r2_minus_shuffled_mean"]
    assert share["added_beyond_base"] > 0.5


def test_spread_is_the_mean_over_arms_of_the_persona_sd_on_call_zero() -> None:
    rows = [(arm, p, c, y + c * 100) for p, y in enumerate([0, 2, 4]) for arm in ("S1", "S4") for c in (0, 1)]
    assert an.spread(frame(rows), "y", ["S1", "S4"]) == pytest.approx(2.0)


def test_placebo_effect_is_a_difference_in_differences() -> None:
    shown = {p: p < 2 for p in range(4)}
    main = frame([("S1", p, 0, 50 + p) for p in range(4)], placebo=shown)
    with_line = frame([("S1", p, 0, 50 + p + 1 + 3 * shown[p]) for p in range(4)], placebo=shown)
    assert an.placebo(with_line, main, "y", RNG, 200).mean == pytest.approx(3.0)  # the +1 drift between runs cancels


TAUS = [([1, 2, 3, 4], [1, 2, 3, 4], 1.0), ([1, 2, 3, 4], [4, 3, 2, 1], -1.0), ([1, 2, 3], [1, 3, 2], 1 / 3)]


@pytest.mark.parametrize(("x", "y", "tau"), [*TAUS, ([1, 1, 2], [1, 2, 3], 2 / np.sqrt(6))])
def test_kendall_tau_b(x: list[float], y: list[float], tau: float) -> None:
    assert an.kendall_tau(x, y) == pytest.approx(tau)


def test_cross_model_compares_rankings_on_shared_arms() -> None:
    rows = [(arm, p, 0, y) for p in range(3) for arm, y in (("S1", 60), ("S4", 70), ("N", 40))]
    df = pd.concat([frame(rows), frame([(a, p, 0, 100 - y) for a, p, _, y in rows]).assign(model="n:y")])
    assert an.cross_model(df, "y", "m:x") == {
        "n:y": {"arms": 3, "kendall_tau": -1.0, "top_arm": "N", "top_matches": False}
    }
    assert an.cross_model(frame(rows), "y", "m:x") == {}
