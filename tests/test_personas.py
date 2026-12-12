import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statement_sim import personas as ps
from statement_sim.__main__ import main
from statement_sim.config import Config
from tests.conftest import FIXTURES, ROOT

ATTITUDES = ["conbus", "conpress", "trust", "bizmoney"]


def test_recs_rows_decode_to_match_codes() -> None:
    households = ps.load_air_fryer_households(FIXTURES / "recs2024_rows.csv")
    first = households[0]  # DOEID 100288: 34, 3 people, 2 kids, MONEYPY 9, high school, Black, renter's code 3
    assert (first.doeid, first.age, first.children) == (100288, 34, 2)
    assert list(first.levels.values()) == [0, 0, 3, 2, 1, 2, 1]  # age, income, region, size, education, race, kids


GSS_ROWS = """id,wtssps,age,income16,region,hompop,hompop_exp,degree,educ,race,hispanic,\
childsinhh,childs_exp,partyid,conbus
1,1,35,22,1,,2,1,12,1,1,,0,6,1
2,1,34,23,4,6,,1,15,2,1,2,,2,3
3,,70,18,2,1,,3,17,3,2,0,,0,2
4,1,50,1,2,1,,2,14,1,1,0,,1,2
5,1,64,26,3,2,,,20,1,1,0,,7,1
"""


def test_gss_codes_land_on_the_recs_levels() -> None:
    g = ps.gss_levels(pd.read_csv(io.StringIO(GSS_ROWS)), ["conbus"])
    assert len(g) == 4  # the row without a cross-section weight is dropped
    assert g["age_band"].tolist() == [1, 0, 2, 2]
    assert g["income_band"].tolist() == [1, 2, 0, 3]  # $90,000-109,999 counts by its lower bound
    assert g["household_size"].tolist() == [1, 3, 0, 1]  # hompop, else the experimental version; 4+ is one level
    # DEGREE: high school is "some college" from 13 years of school; associate is "some college".
    assert g["education"].tolist()[:3] == [1, 2, 2]
    assert np.isnan(g["education"].tolist()[3])
    assert g["race_ethnicity"].tolist() == [1, 2, 1, 1]
    assert g["children"].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert g["party"].tolist()[:3] == ["R", "I", "D"]


def test_read_gss_takes_the_stata_member_from_the_zip(tmp_path: Path) -> None:
    rows = pd.read_csv(FIXTURES / "gss2024_rows.csv")
    dta = tmp_path / "GSS2024.dta"
    rows.to_stata(dta, write_index=False)
    archive = tmp_path / "gss.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(dta, "2024/GSS2024.dta")
    assert len(ps.read_gss(archive, "2024/GSS2024.dta", ATTITUDES)) == len(rows.dropna(subset=["wtssps"]))


def test_gower_distance_is_the_equal_weight_mean_of_scaled_gaps() -> None:
    donors = pd.DataFrame({"age_band": [0, 3], "region": [1, 2], "education": [4, 4]})
    distance = ps.gower({"age_band": 0, "region": 1, "education": 2}, donors, ["age_band", "region", "education"])
    assert distance.tolist() == pytest.approx([(0 + 0 + 0.5) / 3, (1 + 1 + 0.5) / 3])


def test_match_takes_the_nearest_unused_donor_with_a_seeded_tie_break(study: tuple[Config, list[ps.Persona]]) -> None:
    cfg, _ = study
    households = ps.load_air_fryer_households(FIXTURES / "recs2024_rows.csv")
    twins = pd.DataFrame([households[0].levels] * 3)  # three identical donors: every pick is a tie
    fields = list(cfg.personas.match_on)
    picks = ps.match(households[:4], twins, fields, 2, seed=1)
    assert picks == ps.match(households[:4], twins, fields, 2, seed=1)  # deterministic
    assert picks[0][1] == 0.0
    assert max(np.bincount([row for row, _ in picks])) == 2  # nobody used more than twice
    assert {tuple(r for r, _ in ps.match(households[:1], twins, fields, 2, seed=s)) for s in range(10)} != {(0,)}
    with pytest.raises(ValueError, match="cannot cover"):
        ps.match(households[:3], twins.iloc[:1], fields, 2, seed=1)


def test_render_modes_and_the_placebo_half(study: tuple[Config, list[ps.Persona]]) -> None:
    cfg, personas = study
    p = cfg.personas
    for persona in personas:
        full, demo = ps.render(persona, "full", p), ps.render(persona, "demographics", p)
        assert full.startswith(demo)
        assert "major companies" in full
        assert "major companies" not in demo
        assert ps.render(persona, "none", p) == p.none
        story = ps.render(persona, "backstory", p)
        assert story.startswith(demo)
        assert story != full
        assert "major companies" not in story
        assert ps.render(persona, "placebo", p).endswith(p.placebo) is persona.placebo
    assert sum(x.placebo for x in personas) == len(personas) // 2


def test_committed_personas_are_v1_households_with_real_donor_answers(real_cfg: Config) -> None:
    personas = ps.load_personas(ROOT / real_cfg.study.personas)
    v1 = [json.loads(line)["household"]["doeid"] for line in (ROOT / "results/v1/personas.jsonl").open()]
    assert [x.household.doeid for x in personas] == v1
    assert max(np.bincount([x.donor_id for x in personas])) <= real_cfg.personas.max_donor_uses
    for x in personas:
        for mode in ("placebo", "backstory"):
            text = ps.render(x, mode, real_cfg.personas)
            assert 100 <= len(text.split()) <= 170
            assert not any(word in text for word in ("Democrat", "Republican", "liberal", "conservative"))
    lines = [line for codes in real_cfg.personas.backstory.values() for line in codes.values()]
    assert not any("survey" in line.lower() or "confidence" in line for line in lines)
    # Persona 4's donor: a great deal of confidence in major companies; most people can be trusted.
    assert personas[4].attitudes["conbus"] == personas[4].attitudes["trust"] == 1
    story = ps.render(personas[4], "backstory", real_cfg.personas)
    assert "usually sorted it out for me" in story
    assert "have been straight with me" in story


def test_personas_command_refuses_a_download_that_is_not_the_pinned_one(tmp_path: Path) -> None:
    bad = tmp_path / "recs.csv"
    bad.write_text("DOEID\n1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"is not the pinned .*; refusing to parse it"):
        main(["--config", str(ROOT / "study.toml"), "personas", str(bad), str(bad)])


def test_config_rejects_runs_beyond_the_personas_and_rules_on_arms_main_lacks(real_cfg: Config) -> None:
    data = real_cfg.model_dump(mode="json")
    data["runs"]["main"]["personas"] = 101
    data["analysis"]["slope"] = ["S1", "S9"]
    data["analysis"]["index"]["weights"]["reaction"] = 1
    del data["personas"]["backstory"]["trust"]["3"]
    problems = r"asks for 101 personas of 100(?s:.*)arm 'S9' is not in 'main'(?s:.*)'reaction' is not a choice(?s:.*)"
    with pytest.raises(ValueError, match=problems + "backstory line for every"):
        Config.model_validate(data)
