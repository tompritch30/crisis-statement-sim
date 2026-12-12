"""End to end on a synthetic study: every run through the fake provider, then the report offline."""

import json
from pathlib import Path

import pytest

from statement_sim import leaks, report
from statement_sim import run as rn
from statement_sim.config import Config
from statement_sim.personas import Persona
from tests.fakes import FakeProvider, persona_answer


def _run_all(cfg: Config, personas: list[Persona], cache: Path, skip: tuple[str, ...] = ()) -> None:
    for name, model in ((n, m) for n, spec in cfg.runs.items() if n not in skip for m in spec.models):
        rn.run(cfg, name, FakeProvider(model_id=model, jitter=True), personas, cache=cache, workers=1)


def test_a_synthetic_study_reports_every_section(study: tuple[Config, list[Persona]], tmp_path: Path) -> None:
    cfg, personas = study
    _run_all(cfg, personas, tmp_path / "c")
    assert report.write(cfg, personas) == []
    md = (cfg.study.results / "RESULTS.md").read_text()
    numbers = json.loads((cfg.study.results / "results.json").read_text())
    assert "Not run yet" not in md
    assert (cfg.study.results / cfg.report.chart).stat().st_size > 0
    # The fake: +10 for the recall statement; the denial takes off more the more a persona trusts companies.
    rules = [line for line in md.splitlines() if line.startswith("- Rule ")]
    assert [line.split(":")[0] for line in rules] == [f"- Rule {k} ({name})" for k, name in report.RULES.items()]
    assert rules[0].startswith("- Rule 1 (recommendation): S4 RECOMMENDED. S4 - ")
    assert "Rule 2 (recall held constant): BEYOND NOISE" in rules[1]  # the fake reacts to the word "recalling"
    assert "Rule 3 (denial lowest): PASS" in rules[2]
    assert "Rule 4 (persona effects kept): PASS" in rules[3]
    assert "Rule 5 (less caricature): FAIL" in rules[4]  # the fake's trust is its CONBUS line: R² 1
    assert "Rule 6 (personas add spread): PASS" in rules[5]
    assert "Rule 8 (by subgroup): SAME IN EVERY GROUP" in rules[7]
    assert "Rule 9 (cross-model, reported only): HOLDS ACROSS MODELS" in rules[8]
    assert numbers["noise_threshold"] > 0
    assert numbers["rule4.action_index.S1-N.high"] < 0
    assert numbers["rule5.r2"] == pytest.approx(1.0)
    assert numbers["rule9.openai:gpt-6-luna.kendall_tau"] > 0.5  # S1, S2, S3 and C0 tie in the fake but for jitter
    assert numbers["rule9.claude-cli:claude-opus-5-5.top_arm"] == "S4"
    twin = "CLI vs API, same model: anthropic:claude-sonnet-5-5 - claude-cli:claude-sonnet-5-5 = "
    assert twin in rules[8]
    assert abs(numbers["rule9_same_model.anthropic:claude-sonnet-5-5.mean"]) < 100 / 12  # jitter: one check step
    assert "steps of 0.13" in md  # 6 arms: 15 pairs
    first = (cfg.study.results / "RESULTS.md").read_bytes()
    assert report.write(cfg, personas) == []
    assert (cfg.study.results / "RESULTS.md").read_bytes() == first


def test_missing_runs_are_marked_not_run(study: tuple[Config, list[Persona]], tmp_path: Path) -> None:
    cfg, personas = study
    _run_all(cfg, personas, tmp_path / "c", skip=("placebo", "cross-claude", "cross-anthropic", "cross-api"))
    assert report.write(cfg, personas) == []
    md = (cfg.study.results / "RESULTS.md").read_text()
    assert "Not run yet: placebo." in md
    assert "No other model answered." in md
    assert "- Rule 9 (cross-model, reported only): not run yet" in md
    assert "- Rule 7 (placebo): not run yet" in md


def test_a_skipped_rule_quotes_the_earlier_version(study: tuple[Config, list[Persona]], tmp_path: Path) -> None:
    cfg, personas = study
    earlier = tmp_path / "v2" / "results.json"
    earlier.parent.mkdir()
    earlier.write_text(json.dumps({"rules.7": "PASS. Placebo line effect = +0.57", "rules.6": "PASS. full SD 5.82"}))
    study_v3 = cfg.study.model_copy(update={"results": tmp_path / "v3"})
    cfg = cfg.model_copy(update={"study": study_v3, "analysis": cfg.analysis.model_copy(update={"earlier": earlier})})
    _run_all(cfg, personas, tmp_path / "c", skip=("placebo", "cross-claude", "cross-anthropic", "cross-api"))
    assert report.write(cfg, personas) == []
    md = (cfg.study.results / "RESULTS.md").read_text()
    assert "- Rule 7 (placebo): not run in v3; v2: PASS. Placebo line effect = +0.57" in md
    assert "- Rule 6 (personas add spread): PASS." in md  # run in v3, so v2's line is not used
    assert "- Rule 9 (cross-model, reported only): not run yet" in md  # v2 has no rule 9


def test_report_refuses_to_write_when_a_raw_file_leaks(study: tuple[Config, list[Persona]], tmp_path: Path) -> None:
    cfg, personas = study
    leaky = FakeProvider(answer=lambda s, u, sc: {**persona_answer(s, u, sc), "reaction": "see /home/someone/notes"})
    rn.run(cfg, "placebo", leaky, personas, cache=tmp_path / "c")
    hits = report.write(cfg, personas)
    assert hits
    assert all(h.startswith("placebo.jsonl:") for h in hits)
    assert any("/home/ path" in h for h in hits)
    assert not (cfg.study.results / "RESULTS.md").exists()
    assert "someone" not in " ".join(hits)


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("key=" + "sk-ant-" + "a1" * 15, "Anthropic key"),
        ("x " + "AIza" + "B2" * 17, "Google API key"),
        ('{"api_key": "' + "c3" * 10 + '"}', "key assignment"),
        ("OPENAI " + "sk-" + "d4" * 12, "OpenAI-style key"),
        ("t " + "ghp_" + "e5" * 18, "GitHub token"),
        ("t " + "github_pat_" + "f6" * 18, "GitHub token"),
        ("id " + "AKIA" + "G7H8" * 4, "AWS access key id"),
        ("Authorization: Bearer " + "i9" * 15, "bearer token"),
    ],
)
def test_secret_scan_names_the_kind_never_the_match(line: str, kind: str, tmp_path: Path) -> None:
    assert f"f:2: {kind}" in leaks.find("f", f"risk-free line\n{line}\n", leaks.SECRETS)
    path = tmp_path / "x.txt"
    path.write_text(line)
    assert leaks.main([str(path)]) == 1
    assert leaks.main([str(tmp_path / "missing")]) == 0
