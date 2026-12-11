"""Personas from real RECS 2024 rows (tests/fixtures holds ten unmodified rows, fifteen columns)."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from statement_sim.personas import (
    Household,
    load_air_fryer_households,
    persona_text,
    sample_personas,
    sample_vs_frame,
)

ROWS = Path(__file__).parent / "fixtures" / "recs2024_rows.csv"


@pytest.fixture(scope="module")
def households() -> list[Household]:
    return load_air_fryer_households(ROWS)


def household(**changes: object) -> Household:
    base = Household(
        doeid=1,
        weight=1.0,
        age=40,
        age_band="35-49",
        household_size=2,
        children=0,
        income="$50,000 to $59,999",
        income_band="$50,000 to $99,999",
        region="South",
        area="urban",
        tenure="own",
        education="a bachelor's degree",
        race="White",
        hispanic=False,
        housing="detached single-family house",
    )
    return base.model_copy(update=changes)


# --- loading -----------------------------------------------------------------


def test_only_weekly_air_fryer_users_are_kept(households: list[Household]) -> None:
    # The fixture's last two rows (100002, 100015) have AIRFRYER == 0.
    assert [h.doeid for h in households] == [100288, 100135, 100353, 100127, 100060, 100107, 100133, 100169]


def test_codes_are_decoded_with_the_codebook_labels(households: list[Household]) -> None:
    # Row 100288, decoded by hand from the RECS 2024 codebook: WEST, U, TYPEHUQ 5,
    # KOWNRENT 3, age 34, 3 members, 2 children, MONEYPY 9, EDUCATION 2, race 2, SDESCENT 0.
    assert households[0] == Household(
        doeid=100288,
        weight=10365.15,
        age=34,
        age_band="18-34",
        household_size=3,
        children=2,
        income="$40,000 to $49,999",
        income_band="under $50,000",
        region="West",
        area="urban",
        tenure="occupied without payment of rent",
        education="a high school diploma or GED",
        race="Black or African American",
        hispanic=False,
        housing="apartment in a building with 5 or more units",
    )


def test_a_code_missing_from_the_codebook_fails_loudly(tmp_path: Path) -> None:
    lines = ROWS.read_text(encoding="utf-8").splitlines()
    header, first = lines[0], lines[1].split(",")
    first[header.split(",").index("MONEYPY")] = "16"
    bad = tmp_path / "bad.csv"
    bad.write_text(f"{header}\n{','.join(first)}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MONEYPY"):
        load_air_fryer_households(bad)


# --- sampling ----------------------------------------------------------------


def test_sampling_is_reproducible_from_the_seed(households: list[Household]) -> None:
    first = sample_personas(households, 4, np.random.default_rng(7))
    again = sample_personas(households, 4, np.random.default_rng(7))
    other = sample_personas(households, 4, np.random.default_rng(8))
    assert first == again
    assert [p.household.doeid for p in first] != [p.household.doeid for p in other]


def test_sampling_is_without_replacement(households: list[Household]) -> None:
    personas = sample_personas(households, len(households), np.random.default_rng(1))
    assert sorted(p.household.doeid for p in personas) == sorted(h.doeid for h in households)
    assert [p.persona_id for p in personas] == list(range(len(households)))


def test_households_are_drawn_in_proportion_to_their_survey_weight() -> None:
    heavy, light = household(doeid=1, weight=9.0), household(doeid=2, weight=1.0)
    rng = np.random.default_rng(3)
    draws = [sample_personas([heavy, light], 1, rng)[0].household.doeid for _ in range(4000)]
    assert draws.count(1) / len(draws) == pytest.approx(0.9, abs=0.02)


def test_trust_is_split_evenly_and_balanced_within_each_age_band() -> None:
    bands = ["18-34"] * 7 + ["35-49"] * 5 + ["50-64"] * 4 + ["65+"] * 4
    frame = [household(doeid=i, age_band=band) for i, band in enumerate(bands)]
    personas = sample_personas(frame, len(frame), np.random.default_rng(11))
    assert Counter(p.trust for p in personas) == {"high": 10, "low": 10}
    for band in set(bands):
        in_band = Counter(p.trust for p in personas if p.household.age_band == band)
        assert abs(in_band["high"] - in_band["low"]) <= 1


def test_the_persona_text_is_the_rendered_household_and_trust(households: list[Household]) -> None:
    for persona in sample_personas(households, 5, np.random.default_rng(2)):
        assert persona.text == persona_text(persona.household, persona.trust)


# --- text --------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"age": 71},
        {"household_size": 4},
        {"children": 2},
        {"income": "$150,000 to $199,999"},
        {"region": "West"},
        {"area": "rural"},
        {"tenure": "rent"},
        {"education": "some college or an associate's degree"},
        {"race": "Asian"},
        {"hispanic": True},
        {"housing": "mobile home"},
    ],
)
def test_every_decoded_field_reaches_the_text(change: dict[str, object]) -> None:
    assert persona_text(household(**change), "high") != persona_text(household(), "high")


def test_trust_reaches_the_text() -> None:
    assert persona_text(household(), "high") != persona_text(household(), "low")


# --- sample vs frame ---------------------------------------------------------


def test_sample_is_compared_with_the_weighted_frame() -> None:
    frame = [
        household(doeid=1, weight=1.0, region="Northeast", household_size=1),
        household(doeid=2, weight=1.0, region="South", household_size=2),
        household(doeid=3, weight=2.0, region="South", household_size=6),
    ]
    rows = {(r.variable, r.value): (r.sample_share, r.frame_share) for r in sample_vs_frame(frame, frame[:1])}
    assert rows[("region", "South")] == pytest.approx((0.0, 0.75))
    assert rows[("region", "Northeast")] == pytest.approx((1.0, 0.25))
    assert rows[("household size", "4+")] == pytest.approx((0.0, 0.5))
    assert rows[("household size", "1")] == pytest.approx((1.0, 0.25))
