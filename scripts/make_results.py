"""Write the pre-registered results (docs/PREREG.md, rules 1-8 and subgroups) from the raw replies.

Offline: reads `results/raw/<run>.jsonl` and `data/personas.jsonl`, makes no model call,
and writes `results/RESULTS.md`, `results/results.json` (every number the email may quote,
keyed by name) and `results/primary_by_statement.png`. A run with no records yet is
reported as "not run yet"; a partial run is analysed as far as it goes, and every verdict
that uses it is marked provisional with its cell count. If rule 7 fails, only the run table
and rule 7 are written, with a stop banner, and the script exits non-zero. Before writing
anything it refuses to go on if a raw file or an output holds an email address or a local
path (home, temp, drive, WSL or mount paths).

Usage: make results   (runs `uv run python -m scripts.make_results`, so it can import the run table)
"""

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
from statement_sim import needs as nd
from statement_sim.personas import Persona
from statement_sim.runner import load_results
from statement_sim.stimulus import ARMS, FIFTH_ARMS, REWORDED_ARMS
from statement_sim.summary import ArmSummary, summarise

RAW = Path("results/raw")
OUT = Path("results")
PERSONAS = Path("data/personas.jsonl")
STUDY_RUNS = ("main", "retest", "recall-constant", "no-persona", "rewording", "fifth-statement")
# The model passes on the needs codebook (scripts/check_needs.py): in-sample on main, held out on S4/S5.
NEEDS_CHECK, NEEDS_HOLDOUT = "needs-check.jsonl", "needs-check-holdout.jsonl"
FIFTH = ("S5", "S4")  # DECISIONS row 18: S5 minus S4
MAIN_ARMS = (*an.STATEMENTS, an.CONTROL, an.SANITY)
SEED = 20261211
# Rule 5: main's top two arm ids -> their reworded arm ids (docs/DECISIONS.md, "Rewording texts").
REWORDED_IDS: dict[str, str] = {"S4": "S4-rw", "S1": "S1-rw"}
# docs/PREREG.md, "Prediction written before the run" (the PR textbook), best first.
PREDICTED = ("S4", "S1", "S3", "S2")
ORDINALS = ("first", "second", "third", "fourth")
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
    # No user-name pattern: on CI the user is "runner", which matched "runner-up" in the
    # results. Where a user name could leak, it leaks inside a home or temp path, caught above.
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
    codings: Mapping[str, nd.ModelCoding] = field(default_factory=dict)
    holdout_codings: Mapping[str, nd.ModelCoding] = field(default_factory=dict)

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


def prediction_lines(predicted: Sequence[str], ranking: an.Ranking, noise: an.Noise | None) -> list[str]:
    """The opening PREREG promises: the prediction, the main ranking, and where the two agree and differ."""
    observed = ranking.order
    agree = [f"{arm} {ORDINALS[i]}" for i, arm in enumerate(predicted) if observed[i] == arm]
    threshold = "" if noise is None else f"; noise threshold {noise.threshold:.2f}"
    differ = [
        f"predicted {a} above {b}, simulated {b} above {a} "
        f"({ranking.means[b] - ranking.means[a]:.2f} points apart{threshold})"
        for i, a in enumerate(predicted)
        for b in predicted[i + 1 :]
        if observed.index(a) > observed.index(b)
    ]
    simulated = " > ".join(f"{arm} ({ranking.means[arm]:.1f})" for arm in observed)
    return [
        f"- Prediction written in `docs/PREREG.md` before the run: {' > '.join(predicted)}.",
        f"- Simulation, main ranking on check/contact (mean, 0-100): {simulated}.",
        f"- Agree: {', '.join(agree) if agree else 'on no position'}. "
        f"Differ: {'; '.join(differ) if differ else 'nowhere, the order is the same'}.",
    ]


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


def _round_share(values: np.ndarray, step: int) -> float:
    return float(np.mean(values % step == 0))


def _histogram(path: Path, cells: an.Cells, units: Sequence[an.Unit]) -> None:
    """Every main check/contact answer by value, pooled and per arm, multiples of 5 in dark."""
    ink, faint = "#2b4a6f", "#b9c3cf"
    values = {arm: an.valid_values(cells, arm, units) for arm in MAIN_ARMS}
    pooled = np.concatenate(list(values.values()))
    left = max(0, int(pooled.min()) - 2)
    right = min(100, int(pooled.max()) + 2)
    fig = Figure(figsize=(9, 6.6))
    grid = fig.add_gridspec(3, 3, height_ratios=(1.4, 1, 1))
    panels = [(fig.add_subplot(grid[0, :]), f"All six arms pooled (n {pooled.size})", pooled)]
    first = fig.add_subplot(grid[1, 0])
    # The arm panels share one y axis, so bar heights compare across arms.
    arm_axes = [first, *(fig.add_subplot(grid[1 + i // 3, i % 3], sharey=first) for i in range(1, 6))]
    panels += [
        (ax, f"{arm} (n {values[arm].size})", values[arm])
        for ax, arm in zip(arm_axes, MAIN_ARMS, strict=True)
    ]
    xs = np.arange(101)
    on_five = xs % 5 == 0
    for ax, title, v in panels:
        counts = np.bincount(v.astype(np.int64), minlength=101)
        ax.bar(xs[on_five], counts[on_five], width=0.85, color=ink)
        ax.bar(xs[~on_five], counts[~on_five], width=0.85, color=faint)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(left, right)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors="#444444")
    fig.suptitle(
        "Simulated audience, main run: likely to check the unit or contact the company (0-100), "
        "count of answers at each value",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.text(
        0.01,
        0.01,
        f"x axis shows {left}-{right} of 0-100 (no answers outside it); arm panels share one y axis. "
        f"Dark bars are multiples of 5: {_round_share(pooled, 5):.0%} of answers sit on them,\n"
        "so a gap of a few points between arm means is some personas moving up one notch.",
        fontsize=8,
        color="#444444",
    )
    fig.savefig(path, dpi=150, metadata={"Software": None})


def _valid_texts(cells: an.Cells, arm_id: str | None = None) -> dict[str, str]:
    """Cell key -> `still_want` for every valid answer, on one arm or all."""
    return {
        r.key: r.answer.still_want
        for r in cells.by_cell.values()
        if r.answer is not None and (arm_id is None or r.arm_id == arm_id)
    }


def _agreement(
    report: Report, key: str, codings: Mapping[str, nd.ModelCoding], texts: Mapping[str, str], source: str
) -> None:
    """The codebook against the model coder on the codings whose text matches an answer in `texts`."""
    pairs, unusable = [], 0
    for coding in codings.values():
        if coding.labels is None or texts.get(coding.key) != coding.still_want:
            unusable += 1
            continue
        pairs.append((nd.code(coding.still_want), coding.labels.needs))
    if not codings:
        report.add(NOT_RUN)
        return
    if not pairs:
        report.add(f"No usable model codings ({unusable} without labels or not matching a {source} answer).")
        return
    agreement = nd.agreement(pairs)
    report.add(
        *_table(
            ["need", "answers", "codebook yes", "model yes", "agreement", "Cohen's kappa"],
            [
                [
                    a.need,
                    a.n,
                    a.rules_yes,
                    a.model_yes,
                    f"{a.agreement:.0%}",
                    "- (both coders gave the same answer on every case)"
                    if a.kappa is None
                    else f"{a.kappa:.2f}",
                ]
                for a in agreement
            ],
        ),
        "",
        f"Model codings left out (no valid labels, or no matching {source} answer): {unusable}.",
    )
    for a in agreement:
        report.put(f"{key}.{a.need}.n", a.n)
        report.put(f"{key}.{a.need}.agreement", a.agreement)
        report.put(f"{key}.{a.need}.kappa", a.kappa)


# Answers that open by echoing the question ("what do you still want to know or get"), not volunteering.
_ECHO = re.compile(r"^(I want to know|I\Wd want to know|I\Wd like to know|Tell me|Which)")


def _needs_section(report: Report, inputs: Inputs) -> None:
    report.section(
        "Exploratory: needs mentioned in what owners still want (free-text coding, DECISIONS row 16)"
    )
    if not inputs.has("main"):
        report.add(NOT_RUN)
        return
    texts = _valid_texts(inputs.runs["main"])
    echo = sum(bool(_ECHO.match(t)) for t in texts.values())
    report.put("needs.main.echo_openers", echo)
    s5_texts = _valid_texts(inputs.runs["fifth-statement"], "S5")
    s5_refund = (
        f"Refund or replacement is still mentioned in "
        f"{nd.shares([nd.code(t) for t in s5_texts.values()])['refund_replacement']:.0%} of S5 answers, "
        "though S5 already promises it. "
        if s5_texts
        else ""
    )
    report.add(
        "Simulated answers to the last question (what do you still want to know or get from the "
        "company?), coded by a fixed keyword codebook (`src/statement_sim/needs.py`). An answer can "
        'mention several needs; "other" means it mentions none of the five. Shares are of valid answers.',
        "",
        'Caveats. These are mentions, not measured unmet need. The question\'s wording ("know or get") '
        f'shapes the answers: {echo} of {len(texts)} main answers open with "I want to know", "Tell me" '
        f'or "Which". {s5_refund}'
        "The codebook was tuned on the main and recall-constant answers before the model pass, so the "
        "agreement on main is in-sample; the held-out check on fifth-statement answers is the "
        "out-of-sample one. On check_unit and refund_replacement the main agreement is uninformative: "
        "both coders said yes on every sampled answer. Timeline is undercounted: its patterns miss "
        'phrasings such as "quick" or "from now". The model coder\'s instructions called the product '
        '"a recalled kitchen appliance", a slight nudge towards recall needs.',
        "",
    )
    rows = []
    for run in ("main", "recall-constant", "fifth-statement"):
        if not inputs.has(run):
            continue
        # fifth-statement is two arms chosen for the S5 comparison; a pooled row would mean nothing.
        arms = RUNS[run].arm_ids if run == "fifth-statement" else (None, *RUNS[run].arm_ids)
        for arm in arms:
            codes = [nd.code(t) for t in _valid_texts(inputs.runs[run], arm).values()]
            if not codes:
                continue
            shares = nd.shares(codes)
            rows.append([run, arm or "all arms", len(codes), *(f"{shares[need]:.0%}" for need in nd.NEEDS)])
            key = f"needs.{run}.{arm or 'all'}"
            report.put(f"{key}.n", len(codes))
            for need in nd.NEEDS:
                report.put(f"{key}.{need}", shares[need])
    report.add(*_table(["run", "arm", "n answers", *nd.NEEDS], rows))

    report.add(
        "",
        "Agreement of the codebook with one independent model coder (Sonnet 5.5, effort low, same six "
        "labels and definitions). In-sample: a seeded sample of main answers.",
        "",
    )
    _agreement(report, "needs.agreement", inputs.codings, texts, "main")
    report.add(
        "",
        "Out of sample: the same coder on a seeded sample of fifth-statement answers (20 S4, 20 S5), "
        "which the codebook was not tuned on.",
        "",
    )
    fifth_texts = _valid_texts(inputs.runs["fifth-statement"])
    _agreement(report, "needs.holdout_agreement", inputs.holdout_codings, fifth_texts, "fifth-statement")

    overall = nd.shares([nd.code(t) for t in texts.values()])
    top = max((need for need in nd.NEEDS if need != nd.OTHER), key=lambda need: overall[need])
    report.put("needs.top", top)
    candidates = sorted((key, t) for key, t in texts.items() if top in nd.code(t))
    # Examples come from the shortest third of the answers that mention the need, so they stay short.
    short = sorted(candidates, key=lambda kt: (len(kt[1]), kt[0]))[: max(3, len(candidates) // 3)]
    picks = sorted(_rng(16).choice(len(short), size=min(3, len(short)), replace=False))
    report.add(
        "",
        f"Most mentioned need in main: **{top}** ({overall[top]:.0%} of {len(texts)} answers). "
        "Three examples (simulated personas, verbatim, seeded pick):",
        "",
        *(f'- "{short[i][1]}" (arm {short[i][0].split("/")[0]})' for i in picks),
    )


def _fifth_section(report: Report, inputs: Inputs, words: Mapping[str, int]) -> None:
    report.section("Exploratory: fifth statement S5 vs S4 (DECISIONS rows 17-18; both run fresh together)")
    run = "fifth-statement"
    if not inputs.has(run):
        report.add(NOT_RUN)
        return
    cells, ids = inputs.runs[run], RUNS[run].persona_ids or ()
    suffix = inputs.provisional(report, "fifth", [run])
    arm, base = FIFTH
    rng = _rng(18)
    items: tuple[an.Item, ...] = ("trust", "buy_again")
    results = [an.paired_difference(cells, arm, base, ids, item, rng) for item in items]
    rows = []
    for r in results:
        means = {a: an.describe(cells, a, an.persona_units(ids), item=r.item).mean for a in (base, arm)}
        ci = "-" if r.diff is None else f"{r.diff.mean:+.2f} [{r.diff.low:+.2f}, {r.diff.high:+.2f}]"
        rows.append(
            [
                r.item,
                r.n,
                _f(means[base], 2),
                _f(means[arm], 2),
                ci,
                _drops(r.drops),
                "yes" if r.better else "no",
            ]
        )
        report.put(f"fifth.{r.item}.n", r.n)
        report.put(f"fifth.{r.item}.better", r.better)
        if r.diff is not None:
            report.put(f"fifth.{r.item}.diff", r.diff.mean)
            report.put(f"fifth.{r.item}.ci_low", r.diff.low)
            report.put(f"fifth.{r.item}.ci_high", r.diff.high)
    report.add(
        *_table(
            [
                "item (0-10)",
                "n pairs",
                f"{base} mean",
                f"{arm} mean",
                f"{arm} - {base} [95% CI]",
                "dropped",
                "counts as better",
            ],
            rows,
        )
    )
    better = [r.item for r in results if r.better]
    if len(better) == len(results):
        verdict = f"{arm} counts as better"
    elif not better:
        verdict = f"{arm} changed what owners can do, not how they feel"
    else:
        rest = [r.item for r in results if not r.better]
        verdict = (
            f"{arm} counts as better on {', '.join(better)}; on {', '.join(rest)} "
            "it changed what owners can do, not how they feel"
        )
    report.put("fifth.verdict", verdict)
    diffs = [r.diff for r in results if r.diff is not None]
    shifts = ""
    if len(diffs) == len(results) and all(d.low > 0 and d.mean < an.FIFTH_BETTER for d in diffs):
        shifts = (
            f" Both shifts are positive, with intervals clear of zero, but both are under the "
            f"{an.FIFTH_BETTER:g}-point bar."
        )
    report.add(
        "",
        f"Rule (row 18, set before running; that both items must pass was written down after the run, "
        f"DECISIONS 'Clarifying rows 17-18'): {arm} counts as better if, on both trust and buy again, the "
        f"mean paired difference is at least {an.FIFTH_BETTER:g} point and its 95% bootstrap interval "
        f"(2,000 persona resamples) excludes 0. Verdict{suffix}: **{verdict}.**{shifts}",
        "",
    )
    stops = {a: inputs.summaries[run].get(a) for a in (base, arm)}
    stop_shares = {a: s.stop_share for a, s in stops.items() if s is not None}
    saturated = len(stop_shares) == 2 and all(v == 1.0 for v in stop_shares.values())
    report.add(
        f"Check/contact for both arms: {arm} wins it by construction (it tells owners how to check their "
        "unit and what they get), so it is reported, not judged. "
        + (
            "Stop share is saturated: 100% in both arms, so it cannot separate them."
            if saturated
            else "Stop share is reported for reference."
        ),
        "",
    )
    _arm_table(report, inputs, run, RUNS[run].arm_ids, words, 17)


def build(inputs: Inputs) -> Built:
    report = Report()
    words = an.word_counts((*ARMS, *REWORDED_ARMS, *FIFTH_ARMS))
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
    opening = len(report.lines)  # the prediction block goes here once rule 2 has ranked main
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
    else:
        pooled = np.concatenate([an.valid_values(main, arm, main_units) for arm in MAIN_ARMS])
        five, ten = _round_share(pooled, 5), _round_share(pooled, 10)
        report.add(
            "",
            f"Round numbers: {five:.0%} of the {pooled.size} answers are multiples of 5 and {ten:.0%} "
            "multiples of 10 (`primary_histogram.png`), so a gap of a few points between arm means is "
            "some personas moving one notch.",
        )
        report.put("main.primary.share_multiple_of_5", five)
        report.put("main.primary.share_multiple_of_10", ten)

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

    # DECISIONS row 19: under rules 2 and 4 the noise-rule call comes first and is the headline;
    # rank stability follows, because with answers this consistent it is near 100% for any gap.
    both = inputs.has("main") and inputs.has("retest")
    noise = an.noise(main, runs["retest"]) if both else None
    no_noise = "Noise rule: " + (NOT_ENOUGH[0].lower() + NOT_ENOUGH[1:] if both else "retest not run yet.")

    report.section("Rule 2: ranking (main, S1-S4): noise rule first, then rank stability")
    main_rank = an.rank(main, an.STATEMENTS, main_ids, _rng(4)) if inputs.has("main") else None
    if main_rank:
        if noise:
            noise_suffix = inputs.provisional(report, "rule3", ["main", "retest"])
            _call(report, "rule3", "Noise rule (rule 3) call, main", main_rank, noise, noise_suffix)
        else:
            report.add(no_noise)
        report.add("")
        suffix = inputs.provisional(report, "rule2", ["main"])
        _ranking(report, "rule2", main_rank)
        report.add(
            "",
            f"Rank stability (rule 2){suffix}: {main_rank.winner} first in "
            f"{main_rank.first_share[main_rank.winner]:.0%} of resamples: {main_rank.stability}.",
        )
        report.lines[opening:opening] = [
            "",
            f"## Prediction vs simulation{suffix}",
            "",
            *prediction_lines(PREDICTED, main_rank, noise),
        ]
    else:
        report.add(NOT_ENOUGH if inputs.has("main") else NOT_RUN)

    report.section("Rule 3: noise threshold (retest call 1 minus main call 0, S1-S4, personas 0-29)")
    if noise:
        report.add(
            *_table(
                ["pairs", "dropped", "SD of the difference", "threshold (SD / sqrt 2)"],
                [[noise.n_pairs, _drops(noise.drops), f"{noise.sd:.2f}", f"{noise.threshold:.2f}"]],
            ),
            "",
            "The calls that use this threshold lead the rule 2 and rule 4 sections.",
        )
        report.put("rule3.n_pairs", noise.n_pairs)
        report.put("rule3.sd", noise.sd)
        report.put("rule3.threshold", noise.threshold)
        report.put("rule3.dropped_failed", noise.drops.failed)
        report.put("rule3.dropped_mismatched", noise.drops.mismatched)
    else:
        report.add(NOT_ENOUGH if both else NOT_RUN)

    report.section(
        "Rule 4: recall held constant (recall-constant, S1-S4 with a recall in the facts): "
        "noise rule first, then rank stability"
    )
    recall_means, recall_rank = None, None
    if inputs.has("recall-constant"):
        recall_rank = an.rank(runs["recall-constant"], an.RECALL_STATEMENTS, recall_ids, _rng(5))
    if recall_rank:
        suffix = inputs.provisional(report, "rule4", ["recall-constant"])
        if noise:
            _call(report, "rule4", "Rule 4 call (noise rule)", recall_rank, noise, suffix)
        else:
            report.add(no_noise)
        report.add("")
    if inputs.has("recall-constant"):
        recall_means = _arm_table(report, inputs, "recall-constant", an.RECALL_STATEMENTS, words, 2)
    if recall_rank:
        report.add("")
        _ranking(report, "rule4", recall_rank)
        report.add(
            "",
            f"Rank stability{suffix}: {recall_rank.winner} first in "
            f"{recall_rank.first_share[recall_rank.winner]:.0%} of resamples: {recall_rank.stability}"
            + ("; the noise-rule call above is the one that counts." if noise else "."),
        )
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

    _needs_section(report, inputs)
    _fifth_section(report, inputs, words)

    report.section("Failures after retry, per run and arm")
    order = (*MAIN_ARMS, *an.RECALL_STATEMENTS, *(a.id for a in REWORDED_ARMS), *(a.id for a in FIFTH_ARMS))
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
        codings=nd.load_codings(raw / NEEDS_CHECK),
        holdout_codings=nd.load_codings(raw / NEEDS_HOLDOUT),
    )


def main(raw: Path = RAW, out: Path = OUT, personas_path: Path = PERSONAS) -> int:
    leaks = [
        hit for path in sorted(raw.glob("*.jsonl")) for hit in find_leaks(path.name, path.read_text("utf-8"))
    ]
    inputs = load(raw, personas_path)
    built = build(inputs)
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
    if inputs.has("main"):
        _histogram(
            out / "primary_histogram.png",
            inputs.runs["main"],
            an.persona_units(RUNS["main"].persona_ids or ()),
        )
        print(f"wrote {out / 'primary_histogram.png'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
