"""Personas: RECS 2024 air-fryer households, each given the real attitudes of a matched GSS 2024 adult.

The households are v1's: every RECS 2024 household with `AIRFRYER == 1`, 100 drawn by
successive weighted draws (`NWEIGHT`) with seed 71904. RECS has no attitude items, so each
household is matched to a GSS 2024 respondent (the donor) and the donor's own answers fill
the attitude lines. Matching is a nearest-neighbour hot deck (as in R `StatMatch::NND.hotdeck`):

- Both surveys are put on the same codes for the `match_on` fields (age band, income band,
  region, household size, education, race/ethnicity, children at home). Not tenure: GSS 2024
  asks it on ballots 1-2 and TRUST on 2-3, so requiring both leaves one ballot's donors.
- Distance is Gower's: ordinal fields scaled to 0-1 by their range, nominal fields 0 if equal
  else 1, averaged with equal weights. Learned weights would just be one more knob to twiddle.
- Donors are GSS 2024 cross-section respondents (with a weight) who answered every attitude
  item and every match field: complete cases only, so every distance uses every field.
- Households are matched in persona-id order (the weighted draw order). Each takes the nearest
  donor not yet used `max_donor_uses` times; ties go to a donor order shuffled once with a
  seeded generator, so the result is deterministic.
"""

import csv
import io
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from statement_sim.config import Config, Mode, Personas

# RECS 2024 codebook labels (cb2024.xlsx) for codes 1, 2, ..., lower-cased to read inside a sentence.
_RECS_LABELS = {
    column: dict(enumerate(labels.split("|"), start=1))
    for column, labels in {
        "MONEYPY": "less than $10,000|$10,000 to $12,499|$12,500 to $14,999|$15,000 to $19,999|$20,000 to $24,999|"
        "$25,000 to $29,999|$30,000 to $34,999|$35,000 to $39,999|$40,000 to $49,999|$50,000 to $59,999|"
        "$60,000 to $74,999|$75,000 to $99,999|$100,000 to $149,999|$150,000 to $199,999|$200,000 or more",
        "KOWNRENT": "own|rent|occupied without payment of rent",
        "EDUCATION": "less than a high school diploma or GED|a high school diploma or GED|"
        "some college or an associate's degree|a bachelor's degree|a master's, professional or doctoral degree",
        "HOUSEHOLDER_RACE": "White|Black or African American|American Indian or Alaska Native|Asian|"
        "Native Hawaiian or Other Pacific Islander|two or more races",
        "TYPEHUQ": "mobile home|detached single-family house|townhouse, row house or duplex|"
        "apartment in a building with 2 to 4 units|apartment in a building with 5 or more units",
    }.items()
}
REGIONS = ("NORTHEAST", "MIDWEST", "SOUTH", "WEST")
# Ordinal fields and their number of levels; every other match field is nominal.
ORDINAL = {"age_band": 4, "income_band": 4, "household_size": 4, "education": 5}
PARTY = {0: "D", 1: "D", 2: "I", 3: "I", 4: "I", 5: "R", 6: "R", 7: "other"}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Household(_Frozen):
    """One RECS household, decoded, with its match codes. The persona speaks as the respondent: age and
    education are the respondent's, race is the householder's (RECS asks no respondent race)."""

    doeid: int
    weight: float
    age: int
    household_size: int
    children: int
    income: str
    region: str
    area: str
    tenure: str
    education: str
    race: str
    hispanic: bool
    housing: str
    levels: dict[str, int]


class Persona(_Frozen):
    persona_id: int
    household: Household
    donor_id: int
    distance: float
    attitudes: dict[str, int]
    party: str  # the donor's, collapsed to D/I/R/other; for checks only, never rendered
    placebo: bool


def _band(value: float, cuts: Sequence[float]) -> int:
    """The band `value` falls in: `cuts` are the first values of bands 1, 2, ..."""
    return int(np.searchsorted(cuts, value, side="right"))


def _race_ethnicity(hispanic: bool, race: int) -> int:
    """0 Hispanic, 1 White, 2 Black, 3 any other race (RECS race codes 1/2 and GSS 1/2 agree)."""
    return 0 if hispanic else {1: 1, 2: 2}.get(race, 3)


def _household(row: Mapping[str, str]) -> Household:
    def label(column: str) -> str:
        try:
            return _RECS_LABELS[column][int(row[column])]
        except (KeyError, ValueError):
            raise ValueError(f"{column}={row[column]!r} (DOEID {row['DOEID']}) is not in the codebook") from None

    age, size, kids, money = (int(row[c]) for c in ("HHAGE_PUB", "NHSLDMEM_PUB", "NUMCHILD_PUB", "MONEYPY"))
    hispanic = row["SDESCENT"] == "1"
    return Household(
        doeid=int(row["DOEID"]),
        weight=float(row["NWEIGHT"]),
        age=age,
        household_size=size,
        children=kids,
        income=label("MONEYPY"),
        region=row["REGIONC"].title(),
        area={"U": "urban", "R": "rural"}[row["UATYP20"]],
        tenure=label("KOWNRENT"),
        education=label("EDUCATION"),
        race=label("HOUSEHOLDER_RACE"),
        hispanic=hispanic,
        housing=label("TYPEHUQ"),
        levels={
            "age_band": _band(age, (35, 50, 65)),
            "income_band": _band(money, (10, 13, 14)),  # under $50k, to $99,999, to $149,999, $150k+
            "region": REGIONS.index(row["REGIONC"]),
            "household_size": min(size, 4) - 1,
            "education": int(row["EDUCATION"]) - 1,
            "race_ethnicity": _race_ethnicity(hispanic, int(row["HOUSEHOLDER_RACE"])),
            "children": int(kids > 0),
        },
    )


def load_air_fryer_households(csv_path: Path) -> list[Household]:
    """Every RECS 2024 household that uses an air fryer at least weekly, in file order."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        return [_household(row) for row in csv.DictReader(f) if row["AIRFRYER"] == "1"]


def sample_households(households: Sequence[Household], n: int, seed: int) -> list[Household]:
    """v1's draw: `n` successive weighted draws without replacement, the first use of `default_rng(seed)`."""
    weights = np.array([h.weight for h in households])
    picks = np.random.default_rng(seed).choice(len(households), size=n, replace=False, p=weights / weights.sum())
    return [households[i] for i in picks]


_GSS_COLUMNS = ["id", "wtssps", "partyid", "age", "income16", "region", "hompop", "hompop_exp", "degree", "educ"]
_GSS_COLUMNS += ["race", "hispanic", "childsinhh", "childs_exp"]


def read_gss(zip_path: Path, member: str, attitudes: Sequence[str]) -> pd.DataFrame:
    """The GSS 2024 cross-section (respondents with a weight), with match codes, from the NORC Stata zip.

    The file is read with pandas' Stata reader only (no pickle, no code), straight from the zip.
    """
    with zipfile.ZipFile(zip_path) as z:
        raw = pd.read_stata(io.BytesIO(z.read(member)), columns=[*_GSS_COLUMNS, *attitudes], convert_categoricals=False)
    return gss_levels(raw, attitudes)


def gss_levels(raw: pd.DataFrame, attitudes: Sequence[str]) -> pd.DataFrame:
    """GSS rows on the RECS match codes. Missing answers stay NaN."""
    g = raw[raw["wtssps"].notna()]
    size = g["hompop"].fillna(g["hompop_exp"])
    kids = g["childsinhh"].fillna(g["childs_exp"])
    out = pd.DataFrame(
        {
            "donor_id": g["id"],
            "weight": g["wtssps"],
            # income16 code -> band of its lower bound: 22 ($90,000-109,999) is in the $50,000-99,999 band.
            "income_band": g["income16"].map(lambda c: _band(c, (19, 23, 25)), na_action="ignore"),
            "age_band": g["age"].map(lambda a: _band(a, (35, 50, 65)), na_action="ignore"),
            "region": g["region"] - 1,  # GSS 2024 region: 1 northeast .. 4 west, the RECS order
            "household_size": size.clip(upper=4) - 1,
            # DEGREE on the RECS levels; high school with 13+ years of school is "some college".
            "education": [
                np.nan if pd.isna(d) else {0: 0, 1: 2 if y >= 13 else 1, 2: 2, 3: 3, 4: 4}[int(d)]
                for d, y in zip(g["degree"], g["educ"].fillna(0), strict=True)
            ],
            "race_ethnicity": [
                np.nan if pd.isna(h) or pd.isna(r) else _race_ethnicity(h != 1, int(r))
                for h, r in zip(g["hispanic"], g["race"], strict=True)
            ],
            "children": (kids > 0).astype(float).where(kids.notna()),
            "party": g["partyid"].map(PARTY),
            **{a: g[a] for a in attitudes},
        }
    )
    return out.reset_index(drop=True)


def gower(levels: Mapping[str, int], donors: pd.DataFrame, fields: Sequence[str]) -> np.ndarray:
    """Gower distance from one household to every donor: equal-weight mean of per-field distances."""
    parts = []
    for f in fields:
        gap = np.abs(donors[f].to_numpy(dtype=float) - levels[f])
        parts.append(gap / (ORDINAL[f] - 1) if f in ORDINAL else (gap > 0).astype(float))
    distance: np.ndarray = np.mean(parts, axis=0)
    return distance


def match(
    households: Sequence[Household], donors: pd.DataFrame, fields: Sequence[str], max_uses: int, seed: int
) -> list[tuple[int, float]]:
    """(donor row, distance) per household, in order; see the module docstring for the rules."""
    if len(donors) * max_uses < len(households):
        raise ValueError(f"{len(donors)} donors x {max_uses} uses cannot cover {len(households)} households")
    priority = np.random.default_rng([seed, 1]).permutation(len(donors))
    uses = np.zeros(len(donors), dtype=int)
    chosen = []
    for h in households:
        distance = gower(h.levels, donors, fields)
        distance[uses >= max_uses] = np.inf
        best = int(np.lexsort((priority, distance))[0])
        uses[best] += 1
        chosen.append((best, float(distance[best])))
    return chosen


def build(cfg: Config, households: Sequence[Household], gss: pd.DataFrame) -> tuple[list[Persona], dict[str, Any]]:
    """The study personas and the match statistics written next to them."""
    p = cfg.personas
    attitudes = list(p.attitudes)
    sample = sample_households(households, p.size, cfg.study.seed)
    donors = gss.dropna(subset=[*p.match_on, *attitudes]).reset_index(drop=True)
    matches = match(sample, donors, p.match_on, p.max_donor_uses, cfg.study.seed)
    placebo = set(np.random.default_rng([cfg.study.seed, 2]).permutation(p.size)[: p.size // 2].tolist())
    personas = [
        Persona(
            persona_id=i,
            household=h,
            donor_id=int(donors["donor_id"].to_numpy()[row]),
            distance=round(distance, 4),
            attitudes={a: int(donors[a].to_numpy()[row]) for a in attitudes},
            party=str(donors.at[row, "party"]),
            placebo=i in placebo,
        )
        for i, (h, (row, distance)) in enumerate(zip(sample, matches, strict=True))
    ]
    used, fields = donors.iloc[[row for row, _ in matches]], p.match_on
    distances = np.array([d for _, d in matches])
    q = [round(float(x), 4) for x in np.quantile(distances, [0, 0.25, 0.5, 0.75, 1])]
    gss_said = {a: gss.dropna(subset=[a]) for a in attitudes}  # every cross-section answer, weighted
    meta = {
        "households": p.size,
        "donor_pool": len(donors),
        "gss_cross_section": len(gss),
        "match_on": list(p.match_on),
        "distance": {"mean": _share(distances), "exact_share": _share(distances == 0), "quantiles_0_25_50_75_100": q},
        "exact_match_share_by_field": {f: _share(used[f].to_numpy() == [h.levels[f] for h in sample]) for f in fields},
        "distinct_donors": len(uses := Counter(r for r, _ in matches)),
        "personas_sharing_a_donor": sum(n for n in uses.values() if n > 1),
        "distinct_attitude_profiles": len({tuple(x.attitudes.values()) for x in personas}),
        "attitudes": {
            a: {
                str(code): {
                    "personas": _share(np.array([x.attitudes[a] for x in personas]) == code),
                    "gss_weighted": _share(gss_said[a][a] == code, gss_said[a]["weight"]),
                    "donor_pool": _share(donors[a] == code),
                }
                for code in p.attitudes[a]
            }
            for a in attitudes
        },
        # Gallup's direction check (2025: Republicans > independents > Democrats on big business).
        f"{(c := p.party_check).attitude}_{c.code}_by_party": {
            party: {
                "personas": _share(np.array([x.attitudes[c.attitude] == c.code for x in personas if x.party == party])),
                "gss_weighted": _share(said[c.attitude] == c.code, said["weight"]),
            }
            for party, said in gss_said[c.attitude].groupby("party")
            if party in ("D", "I", "R")
        },
        "placebo_personas": len(placebo),
    }
    return personas, meta


def _share(hits: Any, weights: Any = None) -> float | None:
    """Weighted mean of `hits` (booleans or numbers), rounded; None when empty."""
    return round(float(np.average(np.asarray(hits, dtype=float), weights=weights)), 4) if len(hits) else None


def load_personas(path: Path) -> list[Persona]:
    return [Persona.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


_TENURE = {"own": "I own my home.", "rent": "I rent my home."}
_TENURE["occupied without payment of rent"] = "I live there without paying rent."


def _article(noun: str) -> str:
    return "an" if noun[0] in "aeiou" else "a"


def _people(h: Household) -> str:
    if h.household_size == 1:
        return "I live alone."
    if h.children == 0:
        return f"There are {h.household_size} adults in my household."
    kids = "4 or more children" if h.children >= 4 else "1 child" if h.children == 1 else f"{h.children} children"
    return f"There are {h.household_size} people in my household, including {kids} under 18."


def demographics(h: Household, template: str) -> str:
    """The survey facts in the first person: no adjectives about the person, no politcs."""
    age = "I'm 90 or older." if h.age >= 90 else f"I'm {h.age}."
    places = {"housing": f"{_article(h.housing)} {h.housing}", "area": f"{_article(h.area)} {h.area} area"}
    ethnicity = "Hispanic or Latino" if h.hispanic else "not Hispanic or Latino"
    words = h.model_dump(include={"region", "income", "education", "race"})
    return template.format(age=age, **places, tenure=_TENURE[h.tenure], people=_people(h), ethnicity=ethnicity, **words)


def render(persona: Persona, mode: Mode, p: Personas) -> str:
    """The `<person>` text for one persona in one persona mode."""
    if mode == "none":
        return p.none
    facts = demographics(persona.household, p.demographics)
    if mode == "demographics":
        return facts
    lines = p.backstory if mode == "backstory" else p.attitudes
    attitudes = " ".join(lines[a][persona.attitudes[a]] for a in p.attitudes)
    text = p.full.format(demographics=facts, attitudes=attitudes)
    return f"{text} {p.placebo}" if mode == "placebo" and persona.placebo else text
