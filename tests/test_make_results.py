"""`make results` end to end, on real committed pilot replies and on a synthetic set of every run,
and its leak gate."""

import getpass
import json
import math
import shutil
import tempfile
from pathlib import Path

import pytest

from scripts.make_results import NOT_ENOUGH, NOT_RUN, STOPPED_EXIT, build, find_leaks, load, main
from statement_sim.runner import Record
from tests.test_analysis import record

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = ROOT / "data" / "personas.jsonl"
PILOT = ROOT / "results" / "raw" / "pilot-free-text-first.jsonl"  # C0, N, S4 x personas 0-9

# --- leak gate ------------------------------------------------------------------------


def _kinds(hits: list[str]) -> set[str]:
    return {hit.split(": ", 1)[1] for hit in hits}


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("reach me at someone.name@example.co.uk today", "email address"),
        ("saved in /home/someone/dev", "/home/ path"),
        ("cwd /tmp/abc", "/tmp/ path"),
        ("at /Users/someone/x", "/Users/ path"),
        ("at /mnt/c/x", "/mnt/ path"),
        ("at /root/x", "/root/ path"),
        (json.dumps({"raw_text": "C:\\Users\\someone\\file"}), "Windows drive path"),
        ("\\\\wsl.localhost\\ubuntu\\x", "WSL path"),
        ("//wsl.localhost/ubuntu/x", "WSL path"),
        (f"in {Path.home()}", "home directory"),
        (f"in {tempfile.gettempdir()}", "temp directory"),
        (f"hi {getpass.getuser()}, thanks", "user name"),
    ],
)
def test_leak_gate_flags_each_kind_without_echoing_the_match(line: str, kind: str) -> None:
    hits = find_leaks("f", f"clean line\n{line}\n")
    assert kind in _kinds(hits)
    assert all(hit.startswith("f:2:") for hit in hits)
    assert not any("someone" in hit or "ubuntu" in hit for hit in hits)


def test_leak_gate_passes_ordinary_replies_and_json_escapes() -> None:
    text = "\n".join(
        [
            "I'd check the model number @ home. Score 70/100, see /recall page.",
            json.dumps({"raw_text": 'He said:"no"\nthen left'}),  # escapes like :\" and \n are not paths
            f"I made {getpass.getuser()}ato soup",  # the user name only counts as a whole word
        ]
    )
    assert find_leaks("f", text) == []


# --- end to end -------------------------------------------------------------------------


def test_partial_main_from_pilot_replies_reports_what_exists_and_marks_it_provisional(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    shutil.copy(PILOT, raw / "main.jsonl")
    assert main(raw, out, PERSONAS) == 0
    numbers = json.loads((out / "results.json").read_text(encoding="utf-8"))

    # Independent of the package: S4 minus C0 per persona straight from the stored JSON answers.
    stored = [json.loads(line) for line in PILOT.read_text(encoding="utf-8").splitlines()]
    score = {(r["arm_id"], r["persona_id"]): r["answer"]["check_or_contact"] for r in stored}
    expected = sum(score[("S4", p)] - score[("C0", p)] for p in range(10)) / 10
    assert numbers["rule1.S4.shift"] == pytest.approx(expected, abs=1e-4)
    assert numbers["rule1.S4.n"] == 10
    assert numbers["rule1.provisional"] is True
    assert (numbers["runs.main.cells"], numbers["runs.main.planned"], numbers["runs.retest.cells"]) == (
        30,
        600,
        0,
    )
    assert numbers["main.S1.n"] == 0
    assert not any(
        k.startswith(("rule2.", "rule3.", "rule4.", "rule5.", "rule6.", "rule8.")) for k in numbers
    )
    markdown = (out / "RESULTS.md").read_text(encoding="utf-8")
    assert NOT_RUN in markdown
    assert NOT_ENOUGH in markdown  # main has started, but S1-S3 are empty, so no ranking
    assert (out / "primary_by_statement.png").stat().st_size > 0


def _write(path: Path, records: list[Record]) -> None:
    # The loader judges each raw reply afresh, so the reply text must be the answer itself.
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            raw_text = r.answer.model_dump_json() if r.answer else ""
            f.write(r.model_copy(update={"raw_text": raw_text}).model_dump_json() + "\n")


MAIN_BASE = {"S1": 75, "S2": 70, "S3": 65, "S4": 80, "C0": 60, "N": 50}


def _synthetic_runs(raw: Path, main_base: dict[str, int]) -> None:
    """Every run complete. Persona p adds p % 5 to every arm; retest is main +1 for even p, -1 for odd."""
    trust = {"S4": 3, "S1": 5}
    _write(
        raw / "main.jsonl",
        [record(a, p, b + p % 5, trust=trust.get(a, 4)) for a, b in main_base.items() for p in range(100)],
    )
    _write(
        raw / "retest.jsonl",
        [
            record(a, p, b + p % 5 + (1 if p % 2 == 0 else -1), call_index=1)
            for a, b in main_base.items()
            for p in range(30)
        ],
    )
    recall = {"S1-recall": 85, "S2-recall": 80, "S3-recall": 70, "S4-recall": 90}
    _write(
        raw / "recall-constant.jsonl",
        [record(a, p, b + p % 5) for a, b in recall.items() for p in range(100)],
    )
    bare = {a: main_base[a] for a in ("S1", "S2", "S3", "S4", "C0")}
    _write(
        raw / "no-persona.jsonl",
        [record(a, None, b + c % 5, call_index=c) for a, b in bare.items() for c in range(25)],
    )
    _write(
        raw / "rewording.jsonl",
        [record(a, p, b + p % 5) for a, b in {"S4-rw": 78, "S1-rw": 76}.items() for p in range(100)],
    )


def test_a_full_synthetic_study_reaches_every_rule(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _synthetic_runs(raw, MAIN_BASE)
    built = build(load(raw, PERSONAS))
    numbers, markdown = built.report.numbers, "\n".join(built.report.lines)
    assert not built.stopped
    assert NOT_RUN not in markdown
    assert NOT_ENOUGH not in markdown
    assert not any(v for k, v in numbers.items() if k.endswith(".provisional"))

    assert numbers["rule7.passes"] is True
    assert numbers["rule1.S4.shift"] == pytest.approx(20.0)  # 80 - 60, the p % 5 cancels
    assert (numbers["rule2.winner"], numbers["rule2.runner_up"], numbers["rule2.lead"]) == ("S4", "S1", 5.0)
    # 120 differences of +1 and -1: sum of squares 120, ddof=1.
    assert numbers["rule3.n_pairs"] == 120
    assert numbers["rule3.sd"] == pytest.approx(math.sqrt(120 / 119), abs=1e-4)
    assert numbers["rule3.call"] == "stable"
    assert numbers["rule4.winner"] == "S4-recall"
    assert numbers["rule4.s1_s3_order_changed"] is False
    assert numbers["rule5.reworded_gap"] == pytest.approx(2.0)
    assert numbers["rule5.holds"] is True
    assert numbers["rule6.same_ranking"] is True
    assert numbers["rule6.any_mean_over_3"] is False
    assert numbers["rule8.trails_by"] == pytest.approx(2.0)  # S1 trust 5 vs S4 trust 3
    assert numbers["rule8.named"] is True
    # Every synthetic cell is valid, so the 65+ group's n is the count of 65+ respondents in the sample.
    ages = [
        json.loads(line)["household"]["age"] for line in PERSONAS.read_text(encoding="utf-8").splitlines()
    ]
    assert numbers["subgroup.respondent age.65+.S4.n"] == sum(age >= 65 for age in ages)


def test_rule_7_failing_stops_the_report_after_rule_7_and_exits_non_zero(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    _synthetic_runs(raw, {**MAIN_BASE, "N": 90})
    assert main(raw, out, PERSONAS) == STOPPED_EXIT
    numbers = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert numbers["rule7.passes"] is False
    assert {k.split(".")[0] for k in numbers} == {"runs", "words", "rule7"}
    assert not (out / "primary_by_statement.png").exists()


def test_results_refuse_to_write_when_a_raw_file_leaks(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    shutil.copy(PILOT, raw / "main.jsonl")
    (raw / "other.jsonl").write_text('{"raw_text": "see /home/someone/x"}\n', encoding="utf-8")
    assert main(raw, out, PERSONAS) == 1
    assert not out.exists()
