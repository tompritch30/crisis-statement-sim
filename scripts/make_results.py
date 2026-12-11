"""Write the pre-registered results (docs/PREREG.md, rules 1-8 and subgroups) from the raw replies.

Offline: reads `results/raw/<run>.jsonl` and `data/personas.jsonl`, makes no model call,
and writes `results/RESULTS.md`, `results/results.json` (every number the email may quote,
keyed by name) and `results/primary_by_statement.png`. A run with no records yet is
reported as "not run yet"; a partial run is analysed as far as it goes, and every verdict
that uses it is marked provisional with its cell count. If rule 7 fails, only the run table
and rule 7 are written, with a stop banner, and the script exits non-zero. Before writing
anything it refuses to go on if a raw file or an output holds an email address or a local
path (home, temp, user name, drive, WSL or mount paths).

Usage: make results   (runs `uv run python -m scripts.make_results`, so it can import the run table)
"""

import getpass
import json
import math
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from scripts.run_study import RUNS, RunSpec
from statement_sim import analysis as an
from statement_sim.personas import Persona
from statement_sim.runner import load_results
from statement_sim.stimulus import ARMS, REWORDED_ARMS
from statement_sim.summary import ArmSummary, summarise

RAW = Path("results/raw")
OUT = Path("results")
PERSONAS = Path("data/personas.jsonl")
STUDY_RUNS = ("main", "retest", "recall-constant", "no-persona", "rewording")
MAIN_ARMS = (*an.STATEMENTS, an.CONTROL, an.SANITY)
SEED = 20261211
# Rule 5: main's top two arm ids -> their reworded arm ids (docs/DECISIONS.md, "Rewording texts").
REWORDED_IDS: dict[str, str] = {"S4": "S4-rw", "S1": "S1-rw"}
NOT_RUN = "Not run yet."
NOT_ENOUGH = "Not enough data yet: the run has started, but no persona has every cell this rule needs."
STOPPED_EXIT = 2


def _leak_patterns() -> dict[str, re.Pattern[str]]:
    patterns = {
        "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        "/home/ path": re.compile(r"/home/"),
        "/tmp/ path": re.compile(r"/tmp/"),
        "/Users/ path": re.compile(r"/Users/"),
        "/mnt/ path": re.compile(r"/mnt/"),
        "/root/ path": re.compile(r"/root/"),
        "Windows drive path": re.compile(r"\b[A-Za-z]:\\"),
        "WSL path": re.compile(r"[\\/]{2}wsl", re.IGNORECASE),
        "home directory": re.compile(re.escape(str(Path.home()))),
        "temp directory": re.compile(re.escape(tempfile.gettempdir())),
    }
    user = getpass.getuser()
    # A one- or two-letter name would match ordinary words; the path patterns still cover it.
    if len(user) >= 3:
        patterns["user name"] = re.compile(rf"\b{re.escape(user)}\b")
    return patterns


_LEAKS = _leak_patterns()


def _strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def find_leaks(name: str, text: str) -> list[str]:
    """`<name>:<line>: <kind>` for each line holding an email address or a local path.

    A line that is a JSON value is checked on its decoded strings, so JSON escapes cannot
    hide a Windows path or fake one. The matched text itself is never returned, so the
    report cannot leak it.
    """
    hits = []
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            strings = list(_strings(json.loads(line)))
        except json.JSONDecodeError:
            strings = [line]
        hits += [
            f"{name}:{number}: {kind}"
            for kind, pattern in _LEAKS.items()
            if any(pattern.search(s) for s in strings)
        ]
    return hits


def _rng(section: int) -> np.random.Generator:
    # One stream per section, so a run that is still missing cannot move another sections numbers.
    return np.random.default_rng([SEED, section])


def _expected(spec: RunSpec) -> int:
    personas = 1 if spec.persona_ids is None else len(spec.persona_ids)
    return len(spec.arm_ids) * personas * len(spec.call_indices)


def _f(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _table(header: Iterable[str], rows: Iterable[Iterable[object]]) -> list[str]:
    head = list(header)
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
    ]


def _drops(d: an.Drops) -> str:
    text = f"{d.failed} failed, {d.missing} not run"
    return text + (f", {d.mismatched} with mismatched settings" if d.mismatched else "")


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    numbers: dict[str, object] = field(default_factory=dict)

    def put(self, key: str, value: object) -> None:
        self.numbers[key] = round(value, 4) if isinstance(value, float) else value

    def section(self, title: str) -> None:
        self.lines += ["", f"## {title}", ""]

    def add(self, *lines: str) -> None:
        self.lines += lines


@dataclass(frozen=True)
class Built:
    report: Report
    main_means: list[an.ArmMean] | None
    recall_means: list[an.ArmMean] | None
    stopped: bool  # rule 7 failed: nothing past it is reported


@dataclass(frozen=True)
class Inputs:
    runs: Mapping[str, an.Cells]
    summaries: Mapping[str, Mapping[str, ArmSummary]]
    personas: Sequence[Persona]

    def has(self, name: str) -> bool:
        return bool(self.runs[name].by_cell)

    def provisional(self, report: Report, key: str, names: Sequence[str]) -> str:
        """Mark `key` provisional if any run it uses is short of its planned cells; return the label."""
        kept = sum(len(self.runs[n].by_cell) for n in names)
        planned = sum(_expected(RUNS[n]) for n in names)
        report.put(f"{key}.provisional", kept < planned)
        return f" (provisional: {kept} of {planned} cells)" if kept < planned else ""


def _arm_table(
    report: Report, inputs: Inputs, run: str, arm_ids: Sequence[str], words: Mapping[str, int], section: int
) -> list[an.ArmMean]:
    cells, summaries = inputs.runs[run], inputs.summaries[run]
    units = an.persona_units(RUNS[run].persona_ids or ())
    rng = _rng(section)
    means = [an.describe(cells, arm, units, rng=rng) for arm in arm_ids]
    rows = []
    for m in means:
        s = summaries.get(m.arm_id)
        trust = an.describe(cells, m.arm_id, units, item="trust")
        buy = an.describe(cells, m.arm_id, units, item="buy_again")
        ci = m.interval
        rows.append(
            [
                m.arm_id,
                words[m.arm_id.removesuffix("-recall")],
                m.n,
                "-" if ci is None else f"{ci.mean:.1f} [{ci.low:.1f}, {ci.high:.1f}]",
                _f(m.sd),
                "-" if s is None or s.stop_share is None else f"{s.stop_share:.0%}",
                f"{_f(trust.mean)} ({_f(trust.sd)})",
                f"{_f(buy.mean)} ({_f(buy.sd)})",
            ]
        )
        key = f"{run}.{m.arm_id}"
        report.put(f"{key}.n", m.n)
        for name, value in (
            ("primary.mean", m.mean),
            ("primary.sd", m.sd),
            ("primary.ci_low", ci.low if ci else None),
            ("primary.ci_high", ci.high if ci else None),
            ("stop_share", s.stop_share if s else None),
            ("trust.mean", trust.mean),
            ("trust.sd", trust.sd),
            ("buy_again.mean", buy.mean),
            ("buy_again.sd", buy.sd),
        ):
            if value is not None:
                report.put(f"{key}.{name}", value)
    report.add(
        *_table(
            [
                "arm",
                "words",
                "n",
                "check/contact 0-100 mean [95% CI]",
                "SD",
                "stop share",
                "trust 0-10 mean (SD)",
                "buy again 0-10 mean (SD)",
            ],
            rows,
        )
    )
    return means


def _ties(ranking: an.Ranking) -> str:
    if not ranking.ties:
        return "none"
    return "; ".join(" = ".join(group) + " (listed in arm order)" for group in ranking.ties)


def _ranking(report: Report, key: str, ranking: an.Ranking) -> None:
    report.add(
        *_table(
            ["rank", "arm", "mean (n personas)", "share of resamples first"],
            [
                [i, arm, f"{ranking.means[arm]:.1f} ({ranking.n})", f"{ranking.first_share[arm]:.0%}"]
                for i, arm in enumerate(ranking.order, start=1)
            ],
        ),
        "",
        f"Personas dropped (any ranked cell): {_drops(ranking.drops)}. "
        f"Lead of {ranking.winner} over {ranking.runner_up}: {ranking.lead:.1f} points "
        f"[{ranking.lead_low:.1f}, {ranking.lead_high:.1f}]. Tied means: {_ties(ranking)}.",
    )
    report.put(f"{key}.order", list(ranking.order))
    report.put(f"{key}.ties", [list(g) for g in ranking.ties])
    report.put(f"{key}.winner", ranking.winner)
    report.put(f"{key}.runner_up", ranking.runner_up)
    report.put(f"{key}.lead", ranking.lead)
    report.put(f"{key}.lead_ci_low", ranking.lead_low)
    report.put(f"{key}.lead_ci_high", ranking.lead_high)
    report.put(f"{key}.n", ranking.n)
    report.put(f"{key}.stability", ranking.stability)
    for arm, share in ranking.first_share.items():
        report.put(f"{key}.first_share.{arm}", share)


def _call(report: Report, key: str, label: str, ranking: an.Ranking, noise: an.Noise, suffix: str) -> None:
    verdict = an.call(ranking, noise)
    compared = (
        f"{ranking.winner} leads {ranking.runner_up} by {verdict.lead:.2f} points against a noise "
        f"threshold of {verdict.threshold:.2f}, so it {'beats' if verdict.beats_noise else 'does not beat'} "
        "the noise"
    )
    if verdict.final:
        report.add(f"{label}{suffix}: {compared}; call: **{verdict.word}**.")
        report.put(f"{key}.call", verdict.word)
    else:
        pairs = f"{noise.n_pairs} of {an.NOISE_PAIRS} pairs"
        report.add(
            f"{label} (provisional: {pairs}; no final call){suffix}: {compared}; "
            f"it would read **{verdict.word}**."
        )
        report.put(f"{key}.call", None)
        report.put(f"{key}.provisional_call", verdict.word)
        report.put(f"{key}.provisional", True)
    report.put(f"{key}.beats_noise", verdict.beats_noise)


def _chart(path: Path, panels: list[tuple[str, list[an.ArmMean] | None]]) -> None:
    ink, faint = "#2b4a6f", "#8a8a8a"
    # A bare Figure, not pyplot: no GUI backend, no global figure state.
    fig = Figure(figsize=(9, 3.9))
    axes = fig.subplots(1, len(panels), sharex=True)
    intervals = [m.interval for _, ms in panels if ms for m in ms if m.interval]
    left = max(0.0, math.floor(min((i.low for i in intervals), default=5.0) / 5) * 5 - 5)
    right = min(100.0, math.ceil(max((i.high for i in intervals), default=95.0) / 5) * 5 + 5)
    for ax, (title, means) in zip(axes, panels, strict=True):
        ax.set_title(title, fontsize=10, loc="left")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(faint)
        ax.tick_params(colors="#444444", labelsize=9, length=0)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(left, right)
        if not means:
            ax.set_yticks([])
            ax.text(0.5, 0.5, NOT_RUN, transform=ax.transAxes, ha="center", color=faint)
            continue
        y = np.arange(len(means))[::-1]
        for yi, m in zip(y, means, strict=True):
            if m.interval is None:
                continue
            ax.plot(
                [m.interval.low, m.interval.high], [yi, yi], color=ink, linewidth=2, solid_capstyle="round"
            )
            ax.plot(m.interval.mean, yi, "o", color=ink, markersize=7)
            ax.text(
                m.interval.high + 0.6,
                yi,
                f"{m.interval.mean:.1f} (n {m.n})",
                va="center",
                fontsize=8,
                color="#444444",
            )
        ax.set_yticks(y, [m.arm_id.replace("-recall", " + recall") for m in means])
        ax.set_ylim(-0.7, len(means) - 0.3)
    fig.suptitle("Simulated audience: primary outcome by statement", fontsize=11, x=0.01, ha="left")
    # Axis label and caption sit in a band kept free below the panels, so they cannot overlap.
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.text(
        0.5,
        0.06,
        f"Likely to check the unit or contact the company (0-100); axis shows {left:g}-{right:g} of 0-100",
        fontsize=9,
        ha="center",
    )
    fig.text(
        0.01,
        0.01,
        "Dot: mean; line: 95% bootstrap interval of each arm's mean; paired differences are in RESULTS.md.",
        fontsize=8,
        color="#444444",
    )
    fig.savefig(path, dpi=150, metadata={"Software": None})


def _runs_table(report: Report, inputs: Inputs) -> None:
    report.section("Runs")
    rows = []
    for name in STUDY_RUNS:
        cells = inputs.runs[name]
        kept, planned = len(cells.by_cell), _expected(RUNS[name])
        valid = sum(r.answer is not None for r in cells.by_cell.values())
        state = "not run yet" if not kept else ("complete" if kept == planned else "partial")
        rows.append([name, f"{kept} / {planned}", valid, state])
        report.put(f"runs.{name}.cells", kept)
        report.put(f"runs.{name}.planned", planned)
        report.put(f"runs.{name}.valid", valid)
    report.add(*_table(["run", "cells kept / planned", "valid answers", "state"], rows))


def build(inputs: Inputs) -> Built:
    report = Report()
    words = an.word_counts((*ARMS, *REWORDED_ARMS))
    main_ids = RUNS["main"].persona_ids or ()
    recall_ids = RUNS["recall-constant"].persona_ids or ()
    runs = inputs.runs
    main = runs["main"]

    report.add(
        "# Results (simulated audience)",
        "",
        "Every number here comes from a model role-playing survey personas, not from real people. "
        "Generated by `scripts/make_results.py` from `results/raw/`; rules from `docs/PREREG.md`. "
        "Primary outcome: likelihood to check the unit or contact the company (0-100). "
        "Intervals are 95% percentile bootstraps over 2,000 persona resamples. A verdict marked "
        "provisional uses a run that has not finished.",
    )
    _runs_table(report, inputs)
    for arm_id, n in words.items():
        report.put(f"words.{arm_id}", n)

    report.section("Rule 7: sanity (N lowest of the six in main)")
    main_units = an.persona_units(main_ids)
    sanity_means = {arm: an.describe(main, arm, main_units).mean for arm in MAIN_ARMS}
    if not inputs.has("main"):
        report.add(NOT_RUN)
    elif any(m is None for m in sanity_means.values()):
        report.add("Not enough data yet: some of the six arms have no answer.")
    else:
        check = an.sanity({arm: m for arm, m in sanity_means.items() if m is not None})
        suffix = inputs.provisional(report, "rule7", ["main"])
        report.put("rule7.passes", check.passes)
        report.put("rule7.lowest", list(check.lowest))
        means = ", ".join(f"{arm} {m:.1f}" for arm, m in check.means.items())
        if not check.passes:
            report.add(
                f"Means: {means}. Lowest: {', '.join(check.lowest)}. Rule 7 **fails**{suffix}.",
                "",
                "**STOPPED: investigate.** N is not the lowest arm, so by PREREG rule 7 nothing else is "
                "reported until this is understood.",
            )
            return Built(report, None, None, stopped=True)
        report.add(f"Means: {means}. Lowest: N. Rule 7 passes{suffix}.")

    report.section("Per arm, main")
    main_means = _arm_table(report, inputs, "main", MAIN_ARMS, words, 1) if inputs.has("main") else None
    if main_means is None:
        report.add(NOT_RUN)

    report.section("Rule 1: effect vs the holding statement C0 (main, paired by persona)")
    if inputs.has("main"):
        suffix = inputs.provisional(report, "rule1", ["main"])
        rows = []
        for e in an.effects_vs_control(main, main_ids, _rng(3)):
            shift = (
                "-" if e.shift is None else f"{e.shift.mean:+.1f} [{e.shift.low:+.1f}, {e.shift.high:+.1f}]"
            )
            rows.append([e.arm_id, e.n, shift, _drops(e.drops)])
            report.put(f"rule1.{e.arm_id}.n", e.n)
            report.put(f"rule1.{e.arm_id}.dropped_failed", e.drops.failed)
            if e.shift is not None:
                report.put(f"rule1.{e.arm_id}.shift", e.shift.mean)
                report.put(f"rule1.{e.arm_id}.ci_low", e.shift.low)
                report.put(f"rule1.{e.arm_id}.ci_high", e.shift.high)
        report.add(*_table(["arm", "n pairs", "minus C0, points [95% CI]", "dropped"], rows))
        if suffix:
            report.add("", f"Rule 1{suffix}.")
    else:
        report.add(NOT_RUN)

    report.section("Rule 2: ranking and rank stability (main, S1-S4)")
    main_rank = an.rank(main, an.STATEMENTS, main_ids, _rng(4)) if inputs.has("main") else None
    if main_rank:
        suffix = inputs.provisional(report, "rule2", ["main"])
        _ranking(report, "rule2", main_rank)
        report.add(
            "",
            f"Rule 2 verdict{suffix}: {main_rank.winner} first in "
            f"{main_rank.first_share[main_rank.winner]:.0%} of resamples: **{main_rank.stability}**.",
        )
    else:
        report.add(NOT_ENOUGH if inputs.has("main") else NOT_RUN)

    report.section("Rule 3: noise rule (retest call 1 minus main call 0, S1-S4, personas 0-29)")
    both = inputs.has("main") and inputs.has("retest")
    noise = an.noise(main, runs["retest"]) if both else None
    if noise:
        report.add(
            *_table(
                ["pairs", "dropped", "SD of the difference", "threshold (SD / sqrt 2)"],
                [[noise.n_pairs, _drops(noise.drops), f"{noise.sd:.2f}", f"{noise.threshold:.2f}"]],
            ),
            "",
        )
        report.put("rule3.n_pairs", noise.n_pairs)
        report.put("rule3.sd", noise.sd)
        report.put("rule3.threshold", noise.threshold)
        report.put("rule3.dropped_failed", noise.drops.failed)
        report.put("rule3.dropped_mismatched", noise.drops.mismatched)
        if main_rank:
            suffix = inputs.provisional(report, "rule3", ["main", "retest"])
            _call(report, "rule3", "Rule 3 verdict (main)", main_rank, noise, suffix)
        else:
            report.add("Rule 3 verdict: needs the rule 2 ranking; " + NOT_ENOUGH[0].lower() + NOT_ENOUGH[1:])
    else:
        report.add(NOT_ENOUGH if both else NOT_RUN)

    report.section("Rule 4: recall held constant (recall-constant, S1-S4 with a recall in the facts)")
    recall_means, recall_rank = None, None
    if inputs.has("recall-constant"):
        recall_means = _arm_table(report, inputs, "recall-constant", an.RECALL_STATEMENTS, words, 2)
        recall_rank = an.rank(runs["recall-constant"], an.RECALL_STATEMENTS, recall_ids, _rng(5))
    if recall_rank:
        suffix = inputs.provisional(report, "rule4", ["recall-constant"])
        report.add("")
        _ranking(report, "rule4", recall_rank)
        report.add(
            "",
            f"Rule 4 verdict{suffix}: {recall_rank.winner} first in "
            f"{recall_rank.first_share[recall_rank.winner]:.0%} of resamples: **{recall_rank.stability}**.",
        )
        if noise:
            _call(report, "rule4", "With the rule 3 noise threshold", recall_rank, noise, suffix)
        if main_rank:
            changed = an.order_changed(main_rank, recall_rank)
            ties = [g for r in (main_rank, recall_rank) for g in r.ties]
            order_suffix = inputs.provisional(report, "rule4.order", ["main", "recall-constant"])
            report.add(
                f"Order of S1-S3 vs main{order_suffix}: **{'changed' if changed else 'same'}**"
                + (f" (with tied means: {'; '.join(' = '.join(g) for g in ties)})." if ties else ".")
            )
            report.put("rule4.s1_s3_order_changed", changed)
    else:
        report.add(NOT_ENOUGH if inputs.has("recall-constant") else NOT_RUN)

    report.section("Rule 5: rewording (top two from main, each reworded once)")
    top_two = (main_rank.winner, main_rank.runner_up) if main_rank else ()
    if not inputs.has("rewording"):
        report.add(NOT_RUN)
    elif main_rank and not set(top_two) <= REWORDED_IDS.keys():
        report.add(
            f"The reworded arms are for {', '.join(REWORDED_IDS)}, but main's top two are "
            f"{', '.join(top_two)}: rule 5 cannot be applied to these rewordings."
        )
    elif main_rank and noise:
        rw = an.rewording(runs["rewording"], main_rank, REWORDED_IDS, main_ids, noise)
        suffix = inputs.provisional(report, "rule5", ["main", "retest", "rewording"])
        if rw.reworded_gap is None:
            report.add(NOT_ENOUGH)
        else:
            report.add(
                f"Reworded {rw.winner} minus reworded {rw.runner_up}: {rw.reworded_gap:+.2f} points "
                f"(n {rw.n}, dropped {_drops(rw.drops)}); noise threshold {rw.threshold:.2f}. "
                f"Rule 5 verdict{suffix}: the winner **{'holds' if rw.holds else 'does not hold'}**."
            )
            report.put("rule5.reworded_gap", rw.reworded_gap)
            report.put("rule5.n", rw.n)
            report.put("rule5.holds", rw.holds)
    else:
        report.add("Needs the rule 2 ranking and the rule 3 noise threshold; not enough data yet.")

    report.section("Rule 6: do the personas matter? (no-persona vs main, S1-S4 and C0)")
    bare_calls = RUNS["no-persona"].call_indices
    both = inputs.has("main") and inputs.has("no-persona")
    check6 = an.personas_matter(main, runs["no-persona"], main_ids, bare_calls) if both else None
    if check6:
        suffix = inputs.provisional(report, "rule6", ["main", "no-persona"])
        report.add(
            *_table(
                [
                    "arm",
                    "main mean (SD, n)",
                    "no-persona mean (SD, n)",
                    "mean diff",
                    "SD diff",
                    "mean > 3",
                    "SD > 2",
                ],
                [
                    [
                        r.arm_id,
                        f"{_f(r.main.mean)} ({_f(r.main.sd)}, {r.main.n})",
                        f"{_f(r.no_persona.mean)} ({_f(r.no_persona.sd)}, {r.no_persona.n})",
                        f"{r.mean_diff:+.2f}",
                        f"{r.sd_diff:+.2f}",
                        "yes" if r.mean_over else "no",
                        "yes" if r.sd_over else "no",
                    ]
                    for r in check6.rows
                ],
            ),
            "",
            f"Ranking of S1-S4: main {' > '.join(check6.main_order)}; "
            f"no-persona {' > '.join(check6.no_persona_order)}.",
            f"Rule 6 verdict{suffix}: (1) ranking {'same' if check6.same_ranking else 'different'}; "
            f"(2) means differ by more than 3 points: {'yes' if check6.any_mean_over else 'no'}; "
            f"(3) SDs differ by more than 2 points: {'yes' if check6.any_sd_over else 'no'}. "
            + (
                "**The personas did not change the recommendation.**"
                if check6.same_ranking
                else "**The personas changed the ranking.**"
            ),
        )
        for r in check6.rows:
            report.put(f"rule6.{r.arm_id}.mean_diff", r.mean_diff)
            report.put(f"rule6.{r.arm_id}.sd_diff", r.sd_diff)
            report.put(f"rule6.{r.arm_id}.no_persona_mean", r.no_persona.mean)
            report.put(f"rule6.{r.arm_id}.no_persona_sd", r.no_persona.sd)
        report.put("rule6.same_ranking", check6.same_ranking)
        report.put("rule6.any_mean_over_3", check6.any_mean_over)
        report.put("rule6.any_sd_over_2", check6.any_sd_over)
    else:
        report.add(NOT_ENOUGH if both else NOT_RUN)

    report.section("Rule 8: trust trade-off (main, winner vs runner-up, paired)")
    trade = an.trust_tradeoff(main, main_rank, main_ids) if main_rank else None
    if trade:
        suffix = inputs.provisional(report, "rule8", ["main"])
        report.add(
            f"Trust (0-10): {trade.winner} {trade.winner_trust:.1f}, "
            f"{trade.runner_up} {trade.runner_up_trust:.1f} "
            f"(n {trade.n}, dropped {_drops(trade.drops)}). Runner-up minus winner: {trade.trails_by:+.2f} "
            f"(a trade-off is named above +{an.TRUST_TRADEOFF:g}). Rule 8 verdict{suffix}: "
            + (
                "**the recommendation stands; name the trust trade-off.**"
                if trade.named
                else "no trade-off to name."
            )
        )
        report.put("rule8.winner_trust", trade.winner_trust)
        report.put("rule8.runner_up_trust", trade.runner_up_trust)
        report.put("rule8.trails_by", trade.trails_by)
        report.put("rule8.named", trade.named)
    else:
        report.add(NOT_ENOUGH if inputs.has("main") else NOT_RUN)

    report.section(
        "Subgroups (main, hints only; under 30 personas = indicative; age is the survey respondent's, "
        "RECS HHAGE_PUB)"
    )
    if inputs.has("main"):
        main_set = set(main_ids)
        groups = an.subgroups(main, [p for p in inputs.personas if p.persona_id in main_set], MAIN_ARMS)
        rows = []
        for g in groups:
            label = f"{g.split}: {g.level}" + (" (indicative)" if g.indicative else "")
            rows.append([label, g.n_personas, *(f"{_f(m.mean)} ({m.n})" for m in g.means)])
            for m in g.means:
                if m.mean is not None:
                    report.put(f"subgroup.{g.split}.{g.level}.{m.arm_id}.mean", m.mean)
                    report.put(f"subgroup.{g.split}.{g.level}.{m.arm_id}.n", m.n)
        report.add(*_table(["group", "personas", *(f"{a} mean (n)" for a in MAIN_ARMS)], rows))
    else:
        report.add(NOT_RUN)

    report.section("Failures after retry, per run and arm")
    order = (*MAIN_ARMS, *an.RECALL_STATEMENTS, *(a.id for a in REWORDED_ARMS))
    fail_rows = []
    for name in STUDY_RUNS:
        by_arm = inputs.summaries.get(name, {})
        records = list(runs[name].by_cell.values())
        for arm in (by_arm[a] for a in order if a in by_arm):
            retried = sum(r.attempt > 0 for r in records if r.arm_id == arm.arm_id)
            failures = ", ".join(f"{f.value} {n}" for f, n in sorted(arm.failures.items())) or "none"
            fail_rows.append([name, arm.arm_id, f"{arm.n_valid} / {arm.n_cells}", retried, failures])
            report.put(f"failures.{name}.{arm.arm_id}.retried", retried)
            for f, n in arm.failures.items():
                report.put(f"failures.{name}.{arm.arm_id}.{f.value}", n)
    header = ["run", "arm", "valid / cells (after retry)", "cells retried", "failures after retry"]
    report.add(*(_table(header, fail_rows) if fail_rows else [NOT_RUN]))
    return Built(report, main_means, recall_means, stopped=False)


def load(raw: Path, personas_path: Path) -> Inputs:
    personas = [
        Persona.model_validate_json(line) for line in personas_path.read_text(encoding="utf-8").splitlines()
    ]
    loaded = {name: list(load_results(raw / f"{name}.jsonl").values()) for name in STUDY_RUNS}
    return Inputs(
        runs={name: an.Cells.of(records) for name, records in loaded.items()},
        summaries={name: {s.arm_id: s for s in summarise(records)} for name, records in loaded.items()},
        personas=personas,
    )


def main(raw: Path = RAW, out: Path = OUT, personas_path: Path = PERSONAS) -> int:
    leaks = [
        hit for path in sorted(raw.glob("*.jsonl")) for hit in find_leaks(path.name, path.read_text("utf-8"))
    ]
    built = build(load(raw, personas_path))
    markdown = "\n".join(built.report.lines) + "\n"
    numbers = json.dumps(built.report.numbers, indent=1, sort_keys=True) + "\n"
    leaks += find_leaks("RESULTS.md", markdown) + find_leaks("results.json", numbers)
    if leaks:
        print("refusing to write results: personal data or local paths found at", file=sys.stderr)
        for hit in leaks:
            print(f"  {hit}", file=sys.stderr)
        return 1

    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS.md").write_text(markdown, encoding="utf-8")
    (out / "results.json").write_text(numbers, encoding="utf-8")
    print(f"wrote {out / 'RESULTS.md'}\nwrote {out / 'results.json'}", file=sys.stderr)
    if built.stopped:
        print(
            "STOPPED: rule 7 failed (N is not the lowest arm); investigate before reporting.", file=sys.stderr
        )
        return STOPPED_EXIT
    _chart(
        out / "primary_by_statement.png",
        [("main", built.main_means), ("recall held constant", built.recall_means)],
    )
    print(f"wrote {out / 'primary_by_statement.png'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
