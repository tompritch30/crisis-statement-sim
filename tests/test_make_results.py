"""`make results` end to end, on real committed pilot replies and on a synthetic set of every run,
and its leak gate."""

import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import pytest

from scripts.make_results import (
    NOT_ENOUGH,
    NOT_RUN,
    PREDICTED,
    STOPPED_EXIT,
    build,
    find_leaks,
    load,
    main,
    prediction_lines,
)
from statement_sim.analysis import Drops, Ranking
from statement_sim.needs import NEEDS, ModelCoding, NeedLabels
from statement_sim.runner import Record
from tests.test_analysis import record

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs" / "PREREG.md"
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
    assert (out / "primary_histogram.png").stat().st_size > 0
    openers = ("I want to know", "I'd want to know", "I'd like to know", "Tell me", "Which")
    assert numbers["needs.main.echo_openers"] == sum(
        r["answer"]["still_want"].startswith(openers) for r in stored
    )
    assert numbers["main.primary.share_multiple_of_5"] == pytest.approx(
        sum(r["answer"]["check_or_contact"] % 5 == 0 for r in stored) / len(stored), abs=1e-4
    )


def _write(path: Path, records: list[Record]) -> None:
    # The loader judges each raw reply afresh, so the reply text must be the answer itself.
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            raw_text = r.answer.model_dump_json() if r.answer else ""
            f.write(r.model_copy(update={"raw_text": raw_text}).model_dump_json() + "\n")


MAIN_BASE = {"S1": 75, "S2": 70, "S3": 65, "S4": 80, "C0": 60, "N": 50}
# Every persona wants the cause; even ones also want to check their unit, odd ones a refund. So the
# top need is cause, which is not first in the codebook's order.
WANT = ("How do I check if mine is affected? What caused it?", "What caused it? Refund please.")


def _coding(key: str, text: str, needs: set[str]) -> str:
    labels = NeedLabels(**{need: need in needs for need in NEEDS})
    return ModelCoding(
        key=key,
        still_want=text,
        requested_model="m",
        served_model="m",
        stop_reason="tool_use",
        raw_text=labels.model_dump_json(),
        labels=labels,
        input_tokens=0,
        output_tokens=0,
        cost_usd=None,
    ).model_dump_json()


def _synthetic_runs(raw: Path, main_base: dict[str, int]) -> None:
    """Every run complete. Persona p adds p % 5 to every arm; retest is main +1 for even p, -1 for odd."""
    trust = {"S4": 3, "S1": 5}
    _write(
        raw / "main.jsonl",
        [
            record(a, p, b + p % 5, trust=trust.get(a, 4), still_want=WANT[p % 2])
            for a, b in main_base.items()
            for p in range(100)
        ],
    )
    # S5 is one trust point above S4 for every persona and level on buy again.
    _write(
        raw / "fifth-statement.jsonl",
        [record("S4", p, 80, trust=3, buy_again=5) for p in range(100)]
        + [record("S5", p, 90, trust=4, buy_again=5) for p in range(100)],
    )
    # check_unit: codebook yes, no, yes, no; model yes, no, no, no (see the test). The last line
    # codes a text that is not the main answer, so it is left out.
    lines = [
        _coding("S1/0/0", WANT[0], {"check_unit", "cause"}),
        _coding("S1/1/0", WANT[1], {"cause", "refund_replacement"}),
        _coding("S1/2/0", WANT[0], {"cause"}),
        _coding("S1/3/0", WANT[1], {"cause", "refund_replacement"}),
        _coding("S1/4/0", "something else", {"other"}),
    ]
    (raw / "needs-check.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Held out: fifth-statement answers are all "Refund."; the model says refund on S4, other on S5.
    holdout = [_coding("S4/0/0", "Refund.", {"refund_replacement"}), _coding("S5/0/0", "Refund.", {"other"})]
    (raw / "needs-check-holdout.jsonl").write_text("\n".join(holdout) + "\n", encoding="utf-8")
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

    # Needs (row 16): half the 600 main answers are each WANT.
    assert numbers["needs.main.all.n"] == 600
    assert numbers["needs.main.all.check_unit"] == 0.5
    assert numbers["needs.main.all.cause"] == 1.0
    assert numbers["needs.main.S4.refund_replacement"] == 0.5
    assert numbers["needs.main.all.other"] == 0.0
    assert numbers["needs.top"] == "cause"
    assert numbers["needs.fifth-statement.S5.n"] == 100
    assert "needs.fifth-statement.all.n" not in numbers  # no pooled row for the two S5-comparison arms
    # Agreement 3/4, chance .5*.25 + .5*.75 = .5, kappa (.75 - .5) / .5; the mismatched line is left out.
    assert numbers["needs.agreement.check_unit.n"] == 4
    assert numbers["needs.agreement.check_unit.agreement"] == 0.75
    assert numbers["needs.agreement.check_unit.kappa"] == pytest.approx(0.5)
    assert numbers["needs.agreement.refund_replacement.kappa"] == pytest.approx(1.0)
    assert numbers["needs.agreement.cause.kappa"] is None  # both coders yes on all four: undefined
    assert numbers["needs.agreement.timeline.kappa"] is None
    # Held out, refund: codebook yes, yes; model yes, no. Agree 1/2, chance 1*.5 + 0*.5 = .5, kappa 0.
    assert numbers["needs.holdout_agreement.refund_replacement.n"] == 2
    assert numbers["needs.holdout_agreement.refund_replacement.agreement"] == 0.5
    assert numbers["needs.holdout_agreement.refund_replacement.kappa"] == pytest.approx(0.0)

    # S5 (row 18): trust +1 for everyone, buy again level.
    assert numbers["fifth.trust.diff"] == pytest.approx(1.0)
    assert (numbers["fifth.trust.better"], numbers["fifth.buy_again.better"]) == (True, False)
    assert str(numbers["fifth.verdict"]).startswith("S5 counts as better on trust;")
    assert numbers["fifth-statement.S5.primary.mean"] == pytest.approx(90.0)

    # PREREG: the results open with the prediction vs the main ranking, before the run table.
    # Synthetic means S4 82, S1 77, S2 72, S3 67, against the prediction S4 > S1 > S3 > S2.
    opening = markdown.split("## Prediction vs simulation", 1)[1].split("\n## ", 1)
    assert opening[1].startswith("Runs")
    assert "Agree: S4 first, S1 second." in opening[0]
    assert "predicted S3 above S2, simulated S2 above S3 (5.00 points apart" in opening[0]

    # Row 19: under rules 2 and 4 the noise-rule call comes before rank stability.
    for title in ("## Rule 2", "## Rule 4"):
        section = markdown.split(title, 1)[1].split("\n## ", 1)[0]
        assert section.index("noise threshold of") < section.index("Rank stability")


def test_the_prediction_is_the_one_written_in_prereg_before_the_run() -> None:
    line = re.search(r"predicts, for consumers: (.+?)\. Reasons", PREREG.read_text(encoding="utf-8"))
    assert line is not None
    assert tuple(re.findall(r"S\d", line.group(1))) == PREDICTED


def _ranking(order: tuple[str, ...]) -> Ranking:
    means = {arm: 80.0 - 5 * i for i, arm in enumerate(order)}
    return Ranking(
        order=order,
        means=means,
        first_share={arm: float(i == 0) for i, arm in enumerate(order)},
        winner=order[0],
        runner_up=order[1],
        lead=5.0,
        lead_low=5.0,
        lead_high=5.0,
        stability="stable",
        n=10,
        drops=Drops(failed=0, missing=0),
    )


def test_prediction_lines_name_every_agreeing_position_and_every_swapped_pair() -> None:
    *_, same = prediction_lines(PREDICTED, _ranking(PREDICTED), None)
    assert "Agree: S4 first, S1 second, S3 third, S2 fourth." in same
    assert "simulated" not in same  # no swapped pair is named

    *_, reversed_ = prediction_lines(PREDICTED, _ranking(("S2", "S3", "S1", "S4")), None)
    assert "Agree: on no position." in reversed_
    assert reversed_.count("predicted ") == 6  # every one of the 4 choose 2 pairs is swapped
    assert "predicted S4 above S2, simulated S2 above S4 (15.00 points apart)" in reversed_


def test_rule_7_failing_stops_the_report_after_rule_7_and_exits_non_zero(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    _synthetic_runs(raw, {**MAIN_BASE, "N": 90})
    assert main(raw, out, PERSONAS) == STOPPED_EXIT
    numbers = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert numbers["rule7.passes"] is False
    assert {k.split(".")[0] for k in numbers} == {"runs", "words", "rule7"}
    assert not (out / "primary_by_statement.png").exists()
    assert not (out / "primary_histogram.png").exists()


def test_results_refuse_to_write_when_a_raw_file_leaks(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    shutil.copy(PILOT, raw / "main.jsonl")
    (raw / "other.jsonl").write_text('{"raw_text": "see /home/someone/x"}\n', encoding="utf-8")
    assert main(raw, out, PERSONAS) == 1
    assert not out.exists()
