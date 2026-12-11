"""Personas: US households that use an air fryer weekly, drawn from the 2024 RECS public microdata.

The sampling frame is every RECS 2024 household with `AIRFRYER == 1`. Households are
picked by successive weighted draws without replacement, approximately proportional
to the survey weight at n/N = 100/7,134 = 1.4%, so the sample stands for air-fryer
households nationally rather than for the survey's respondents. Trust in big business
is not in the survey: it is assigned, half high and half low within each age band, so
its effect can be read without confounding.
"""

import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

AgeBand = Literal["18-34", "35-49", "50-64", "65+"]
Trust = Literal["high", "low"]

AGE_BANDS: tuple[AgeBand, ...] = ("18-34", "35-49", "50-64", "65+")
INCOME_BANDS = ("under $50,000", "$50,000 to $99,999", "$100,000 to $149,999", "$150,000 or more")


class RecsColumn(BaseModel):
    """One RECS 2024 column as the codebook describes it, with the labels used here per CSV code."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str
    labels: dict[str, str] = {}


# From the RECS 2024 public codebook (cb2024.xlsx, public release v1). Labels are the
# codebook's, lower-cased to read inside a sentence; two codebook typos are fixed:
# MONEYPY 14 ("$150,000 -$1999,999") and HOUSEHOLDER_RACE 2 ("African/American").
RECS_COLUMNS: dict[str, RecsColumn] = {
    "DOEID": RecsColumn(description="Unique identifier for each respondent"),
    "NWEIGHT": RecsColumn(description="Final Analysis Weight"),
    "AIRFRYER": RecsColumn(
        description="Air fryer used at least once per week", labels={"1": "yes", "0": "no"}
    ),
    "HHAGE_PUB": RecsColumn(description="Respondent age, top coded (18-90)"),
    "NHSLDMEM_PUB": RecsColumn(description="Number of household members"),
    "NUMCHILD_PUB": RecsColumn(description="Number of household members age 17 or younger, top coded (0-4)"),
    "MONEYPY": RecsColumn(
        description="Annual gross household income for the past year",
        labels={
            "1": "less than $10,000",
            "2": "$10,000 to $12,499",
            "3": "$12,500 to $14,999",
            "4": "$15,000 to $19,999",
            "5": "$20,000 to $24,999",
            "6": "$25,000 to $29,999",
            "7": "$30,000 to $34,999",
            "8": "$35,000 to $39,999",
            "9": "$40,000 to $49,999",
            "10": "$50,000 to $59,999",
            "11": "$60,000 to $74,999",
            "12": "$75,000 to $99,999",
            "13": "$100,000 to $149,999",
            "14": "$150,000 to $199,999",
            "15": "$200,000 or more",
        },
    ),
    "REGIONC": RecsColumn(
        description="Census Region",
        labels={"NORTHEAST": "Northeast", "MIDWEST": "Midwest", "SOUTH": "South", "WEST": "West"},
    ),
    "UATYP20": RecsColumn(description="2020 Census Urban Type Code", labels={"U": "urban", "R": "rural"}),
    "KOWNRENT": RecsColumn(
        description="Own or rent",
        labels={"1": "own", "2": "rent", "3": "occupied without payment of rent"},
    ),
    "EDUCATION": RecsColumn(
        description="Highest education completed by respondent",
        labels={
            "1": "less than a high school diploma or GED",
            "2": "a high school diploma or GED",
            "3": "some college or an associate's degree",
            "4": "a bachelor's degree",
            "5": "a master's, professional or doctoral degree",
        },
    ),
    "HOUSEHOLDER_RACE": RecsColumn(
        description="Householder (respondent) race, derived from individual race variables",
        labels={
            "1": "White",
            "2": "Black or African American",
            "3": "American Indian or Alaska Native",
            "4": "Asian",
            "5": "Native Hawaiian or Other Pacific Islander",
            "6": "two or more races",
        },
    ),
    "SDESCENT": RecsColumn(description="Respondent is Hispanic or Latino", labels={"1": "yes", "0": "no"}),
    "TYPEHUQ": RecsColumn(
        description="Type of housing unit",
        labels={
            "1": "mobile home",
            "2": "detached single-family house",
            "3": "townhouse, row house or duplex",
            "4": "apartment in a building with 2 to 4 units",
            "5": "apartment in a building with 5 or more units",
        },
    ),
}


class Household(BaseModel):
    """One RECS household, decoded. The respondent is the householder the persona speaks as."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doeid: int
    weight: float
    age: int
    age_band: AgeBand
    household_size: int
    children: int
    income: str
    income_band: str
    region: str
    area: Literal["urban", "rural"]
    tenure: str
    education: str
    race: str
    hispanic: bool
    housing: str


class Persona(BaseModel):
    """A sampled household with its assigned trust level and the first-person text the model is given."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    persona_id: int
    household: Household
    trust: Trust
    text: str


@dataclass(frozen=True)
class ShareRow:
    """Share of one value of one variable in the sample and in the weighted frame."""

    variable: str
    value: str
    sample_share: float
    frame_share: float


def _label(row: Mapping[str, str], column: str) -> str:
    code = row[column]
    try:
        return RECS_COLUMNS[column].labels[code]
    except KeyError:
        raise ValueError(f"{column}={code!r} (DOEID {row['DOEID']}) is not in the RECS codebook") from None


def _age_band(age: int) -> AgeBand:
    if age < 35:
        return "18-34"
    if age < 50:
        return "35-49"
    if age < 65:
        return "50-64"
    return "65+"


def _income_band(moneypy: int) -> str:
    if moneypy <= 9:
        return INCOME_BANDS[0]
    if moneypy <= 12:
        return INCOME_BANDS[1]
    if moneypy == 13:
        return INCOME_BANDS[2]
    return INCOME_BANDS[3]


def _household(row: Mapping[str, str]) -> Household:
    age = int(row["HHAGE_PUB"])
    return Household(
        doeid=int(row["DOEID"]),
        weight=float(row["NWEIGHT"]),
        age=age,
        age_band=_age_band(age),
        household_size=int(row["NHSLDMEM_PUB"]),
        children=int(row["NUMCHILD_PUB"]),
        income=_label(row, "MONEYPY"),
        income_band=_income_band(int(row["MONEYPY"])),
        region=_label(row, "REGIONC"),
        area="urban" if _label(row, "UATYP20") == "urban" else "rural",
        tenure=_label(row, "KOWNRENT"),
        education=_label(row, "EDUCATION"),
        race=_label(row, "HOUSEHOLDER_RACE"),
        hispanic=_label(row, "SDESCENT") == "yes",
        housing=_label(row, "TYPEHUQ"),
    )


def load_air_fryer_households(csv_path: Path) -> list[Household]:
    """Every household in the RECS 2024 public CSV that uses an air fryer at least weekly, in file order."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        return [_household(row) for row in csv.DictReader(f) if _label(row, "AIRFRYER") == "yes"]


def _balanced_trust(households: Sequence[Household], rng: np.random.Generator) -> list[Trust]:
    # Alternate high/low down a list grouped by age band and shuffled within it: each band
    # and the whole sample end up within one of an even split.
    tiebreak = rng.permutation(len(households))
    band = [AGE_BANDS.index(h.age_band) for h in households]
    order = sorted(range(len(households)), key=lambda i: (band[i], tiebreak[i]))
    start = int(rng.integers(2))
    trust: list[Trust] = ["low"] * len(households)
    for position, i in enumerate(order):
        if (position + start) % 2 == 0:
            trust[i] = "high"
    return trust


def sample_personas(households: Sequence[Household], n: int, rng: np.random.Generator) -> list[Persona]:
    """Draw `n` households by successive weighted draws without replacement; ids follow draw order."""
    weights = np.array([h.weight for h in households])
    picks = rng.choice(len(households), size=n, replace=False, p=weights / weights.sum())
    chosen = [households[i] for i in picks]
    trusts = _balanced_trust(chosen, rng)
    return [
        Persona(persona_id=i, household=h, trust=t, text=persona_text(h, t))
        for i, (h, t) in enumerate(zip(chosen, trusts, strict=True))
    ]


_TENURE = {
    "own": "I own my home.",
    "rent": "I rent my home.",
    "occupied without payment of rent": "I live there without paying rent.",
}
_TRUST = {
    "high": "In general I have quite a lot of confidence in big businesses.",
    "low": "In general I have very little confidence in big businesses.",
}


def _article(noun: str) -> str:
    return "an" if noun[0] in "aeiou" else "a"


def _people(household: Household) -> str:
    if household.household_size == 1:
        return "I live alone."
    if household.children == 0:
        return f"There are {household.household_size} adults in my household."
    if household.children >= 4:
        kids = "4 or more children"  # NUMCHILD_PUB is top coded at 4
    elif household.children == 1:
        kids = "1 child"
    else:
        kids = f"{household.children} children"
    return f"There are {household.household_size} people in my household, including {kids} under 18."


def persona_text(household: Household, trust: Trust) -> str:
    """First-person backstory from survey facts only: no adjectives about the person, no politics."""
    age = "I'm 90 or older." if household.age >= 90 else f"I'm {household.age}."
    ethnicity = "Hispanic or Latino" if household.hispanic else "not Hispanic or Latino"
    home = f"{_article(household.housing)} {household.housing}"
    place = f"{_article(household.area)} {household.area} area"
    return " ".join(
        [
            age,
            f"I live in {home} in {place} in the {household.region} of the US.",
            _TENURE[household.tenure],
            _people(household),
            f"My household's income last year was {household.income}.",
            f"The most education I've completed is {household.education}.",
            f"On surveys I give my race as {household.race}, and I'm {ethnicity}.",
            _TRUST[trust],
        ]
    )


def _size_band(household: Household) -> str:
    return "4+" if household.household_size >= 4 else str(household.household_size)


_COMPARED: dict[str, tuple[Callable[[Household], str], tuple[str, ...]]] = {
    "age band": (lambda h: h.age_band, AGE_BANDS),
    "region": (lambda h: h.region, ("Northeast", "Midwest", "South", "West")),
    "income band": (lambda h: h.income_band, INCOME_BANDS),
    "household size": (_size_band, ("1", "2", "3", "4+")),
}


def sample_vs_frame(frame: Sequence[Household], sample: Sequence[Household]) -> list[ShareRow]:
    """Unweighted shares in the sample next to survey-weighted shares in the frame.

    With (approximately) weight-proportional draws the two should match up to sampling noise
    (about +/- 10 points for a 25% share at n=100).
    """
    total_weight = sum(h.weight for h in frame)
    rows = []
    for variable, (value_of, values) in _COMPARED.items():
        for value in values:
            rows.append(
                ShareRow(
                    variable=variable,
                    value=value,
                    sample_share=sum(value_of(h) == value for h in sample) / len(sample),
                    frame_share=sum(h.weight for h in frame if value_of(h) == value) / total_weight,
                )
            )
    return rows
