"""`results/RESULTS.md`, `results/results.json` and one chart, from the raw replies, offline.

The report applies docs/PREREG-v3.md rules 1-9 and opens with one line per rule. Each section
draws its bootstrap from its own seed (study seed + section title), so adding or reordering
sections changes no other section's numbers. Sections whose runs have no answers say "not run
yet". Before writing, every raw file and output is checked for secrets and private paths
(`leaks.py`); any hit stops the report.
"""

import json
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from statement_sim import analysis as an
from statement_sim.config import Config
from statement_sim.leaks import PRIVATE, SECRETS, find
from statement_sim.personas import Persona
from statement_sim.run import Record, cells, load

_FIRST = ("recommendation", "recall held constant", "denial lowest", "persona effects kept", "less caricature")
_LATER = ("personas add spread", "placebo", "by subgroup", "cross-model, reported only")
RULES = dict(enumerate((*_FIRST, *_LATER), 1))
_VERDICT = {True: "PASS", False: "FAIL"}


def _fmt(x: object) -> str:
    if isinstance(x, an.Interval):
        return "n/a" if x.n == 0 else f"{x.mean:+.2f} [{x.low:+.2f}, {x.high:+.2f}] (n={x.n})"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def _earlier(cfg: Config) -> dict[int, str]:
    """Rule lines for runs this version skipped, quoting the frozen result of the version before."""
    path = cfg.analysis.earlier
    if path is None:
        return {}
    old, now, then = json.loads(path.read_text("utf-8")), cfg.study.results.name, path.parent.name
    return {k: f"not run in {now}; {then}: {old[f'rules.{k}']}" for k in RULES if f"rules.{k}" in old}


def _table(head: list[str], rows: Sequence[Sequence[object]], intro: str = "") -> list[str]:
    """A markdown table, after `intro` if given."""
    lines = [f"| {' | '.join(head)} |", f"|{'---|' * len(head)}", *(f"| {' | '.join(map(_fmt, r))} |" for r in rows)]
    return [intro, "", *lines, ""] if intro else [*lines, ""]


def _flat(prefix: str, value: object, out: dict[str, Any]) -> None:
    if isinstance(value, an.Interval):
        value = {"mean": value.mean, "low": value.low, "high": value.high, "n": value.n}
    if isinstance(value, dict):
        for k, v in value.items():
            _flat(f"{prefix}.{k}", v, out)
    elif isinstance(value, float):
        out[prefix] = None if np.isnan(value) else round(value, 4)
    else:
        out[prefix] = value


def build(cfg: Config, records: dict[str, list[Record]], personas: list[Persona]) -> tuple[str, dict[str, Any], Figure]:
    a, n_boot, small = cfg.analysis, cfg.study.bootstrap, cfg.analysis.indicative_below
    by = f"p_{a.subgroup}"  # persona attributes carry a p_ prefix in the answer table
    match = [f"p_{x}" for x in cfg.personas.match_on]
    fields = [*(f"p_{x}" for x in cfg.personas.attitudes), *match]
    df = an.table([r for rs in records.values() for r in rs], personas, cfg.questions, a.index)
    model = cfg.runs[a.main].models[0]  # the study model; other models enter only rule 9
    runs = {name: df[df["run"] == name] for name in cfg.runs}
    main = runs[a.main][runs[a.main]["model"] == model]
    noise = an.noise(main[main["arm"].isin(a.noise_arms)], a.primary)
    numbers: dict[str, Any] = {"noise_threshold": noise}
    rules: dict[int, str] = {}
    md: list[str] = []

    def rng(name: str) -> np.random.Generator:
        return np.random.default_rng([cfg.study.seed, zlib.crc32(name.encode())])

    def section(title: str, needs: list[str], body: Callable[[np.random.Generator], list[str]]) -> None:
        md.extend([f"## {title}", ""])
        missing = [r for r in needs if runs[r].empty]
        md.extend([f"Not run yet: {', '.join(missing)}.", ""] if missing else body(rng(title)))

    run_rows = []
    for name, rs in records.items():
        failures = Counter(str(r.failure) for r in rs if r.answer is None)
        planned = sum(len(cells(cfg, name, m)) for m in cfg.runs[name].models)
        valid, spent = sum(r.answer is not None for r in rs), sum(r.cost_usd or 0 for r in rs)
        run_rows.append([name, planned, valid, dict(failures) or "-", f"${spent:.2f}"])
        numbers[f"runs.{name}"] = {"planned": planned, "valid": valid, "failed": dict(failures)}
    md += ["## Runs", "", *_table(["run", "planned cells", "valid", "failed after retry", "cost"], run_rows)]

    def main_body(r: np.random.Generator) -> list[str]:
        arms = ", ".join(a.noise_arms)
        out = [f"Noise threshold: SD of call 1 - call 0 on {a.primary} over {arms}, / sqrt 2 = {noise:.2f}.", ""]
        for item in a.items:
            means, vs = an.arm_means(main, item, r, n_boot), an.versus(main, item, a.control, r, n_boot)
            ranked = an.ranking(main, item)
            numbers[f"main.{item}"] = {"means": means, f"minus_{a.control}": vs, "ranking": [x for x, _ in ranked]}
            rows = [[arm, means[arm], vs.get(arm, "-")] for arm, _ in ranked]
            out += [f"### {item}", "", *_table(["arm", "mean [95% CI]", f"minus {a.control}, paired"], rows)]
        ranked = an.ranking(main, a.primary)
        (top, _), (second, _) = ranked[:2]
        lead = an.paired(main, a.primary, top, second, r, n_boot)
        ok = bool(lead.mean > noise and lead.low > 0)
        numbers["rule1"] = {"top": top, "second": second, "lead": lead, "recommended": ok}
        call = f"{top} RECOMMENDED" if ok else f"TOO CLOSE TO CALL ({top}, {second}): rests on rule 2"
        rules[1] = f"{call}. {top} - {second} = {_fmt(lead)}, noise threshold {noise:.2f}"
        lowest = ranked[-1][0]
        rules[3] = f"{_VERDICT[bool(lowest == a.denial)]}. Lowest on {a.primary}: {lowest} (expected {a.denial})"
        return out

    section(f"Main run ({model}): rules 1 and 3", [a.main], main_body)

    def recall_body(r: np.random.Generator) -> list[str]:
        x, y = a.recall
        recall = runs[a.recall_run]
        diff = an.paired(recall, a.primary, x, y, r, n_boot)
        numbers["rule2"] = {"means": an.arm_means(recall, a.primary, r, n_boot), "difference": diff}
        within = abs(diff.mean) <= noise
        reading = "the recall, not the wording, drives the lead" if within else "the wording adds beyond the recall"
        rules[2] = (
            f"{'WITHIN NOISE' if within else 'BEYOND NOISE'}: {reading}. {x} - {y} = {_fmt(diff)}, noise {noise:.2f}"
        )
        rows = [[k, v] for k, v in numbers["rule2"]["means"].items()] + [[f"{x} - {y}, paired", diff]]
        return _table(["arm", f"{a.primary} mean [95% CI]"], rows)

    section("Recall held constant: rule 2", [a.recall_run, a.main], recall_body)

    def slope_body(r: np.random.Generator) -> list[str]:
        rows = []
        for item in (a.primary, a.trust):
            for x, y in (a.slope, *a.slopes_reported):
                numbers[f"rule4.{item}.{x}-{y}"] = s = an.slope(main, item, x, y, by, r, n_boot)
                rows.append([item, f"{x} - {y}", s, "gated" if (item, (x, y)) == (a.primary, a.slope) else "reported"])
        x, y = a.slope
        gated = numbers[f"rule4.{a.primary}.{x}-{y}"]
        rules[4] = f"{_VERDICT[bool(gated.high < 0)]}. Slope of {x} - {y} on {a.subgroup}: {_fmt(gated)}, predicted < 0"
        head = ["item", "contrast", f"slope per {a.subgroup} step [95% CI]", "status"]
        return _table(head, rows, f"Per-persona contrast (calls averaged) on the {a.subgroup} code, least squares.")

    section("Persona effects: rule 4", [a.main], slope_body)

    def variance_body(r: np.random.Generator) -> list[str]:
        numbers["rule5"] = s = an.variance_share(main, a.trust, fields, match, r, a.shuffles)
        ok = s["shuffled_p95"] < s["r2"] < a.caricature_max
        rules[5] = (
            f"{_VERDICT[ok]}. R² of {a.trust} on persona fields = {s['r2']:.3f} (needs < {a.caricature_max} and > "
            f"shuffled 95th pct {s['shuffled_p95']:.3f}; v2: 0.887 on a 0-10 item)"
        )
        intro = (
            f"{a.trust} per persona and arm (calls averaged, centred on the arm mean) on the attitude and match "
            f"fields as categories. Shuffled control: fields reassigned across personas, {a.shuffles} times. "
            "Ceiling: R² on persona id. Added: R² the attitudes add beyond the match fields."
        )
        return _table(["measure", "value"], [[k, v] for k, v in s.items()], intro)

    section("How much persona fields explain: rule 5", [a.main], variance_body)

    def modes_body(_: np.random.Generator) -> list[str]:
        mode_df = {m: main if name == a.main else runs[name] for m, name in a.modes.items()}
        arms = sorted(set.intersection(*(set(d["arm"]) for d in mode_df.values())))
        numbers["rule6"] = sd = {m: an.spread(d, a.primary, arms) for m, d in mode_df.items()}
        spreads = ", ".join(f"{m} SD {sd[m]:.2f}" for m in ("full", "demographics", "none"))
        rules[6] = f"{_VERDICT[bool(sd['full'] > sd['demographics'])]}. {spreads}"
        intro = f"SD across personas of call-0 {a.primary}, mean over {', '.join(arms)}."
        return _table(["mode", "SD"], [[m, v] for m, v in sd.items()], intro)

    section("Spread by persona mode: rule 6", list(a.modes.values()), modes_body)

    def placebo_body(r: np.random.Generator) -> list[str]:
        numbers["rule7"] = effect = an.placebo(runs[a.placebo], main, a.primary, r, n_boot)
        rules[7] = (
            f"{_VERDICT[bool(abs(effect.mean) < noise)]}. Placebo line effect (diff in diff) = {_fmt(effect)}, "
            f"noise {noise:.2f}"
        )
        return _table(["item", "effect of the line, diff in diff [95% CI]"], [[a.primary, effect]])

    section("Placebo line: rule 7", [a.placebo, a.main], placebo_body)

    def subgroup_body(_: np.random.Generator) -> list[str]:
        top, rows, differ = an.ranking(main, a.primary)[0][0], [], []
        for lv in sorted(main[by].dropna().unique()):
            d = main[main[by] == lv]
            n, ranked = d["persona_id"].nunique(), an.ranking(d, a.primary)
            note = f"indicative, exploratory (n < {small})" if n < small else ""
            rows.append([f"{lv:g}", n, " > ".join(f"{arm} {m:.1f}" for arm, m in ranked), note])
            numbers[f"rule8.{lv:g}"] = {"n": n, "top": ranked[0][0]}
            if ranked[0][0] != top:
                differ.append(f"{a.subgroup}={lv:g} tops {ranked[0][0]} (n={n}{', indicative' if note else ''})")
        rules[8] = "SAME IN EVERY GROUP" if not differ else "DIFFERS: " + "; ".join(differ)
        return _table([f"{a.subgroup} level", "personas", f"ranking on {a.primary}", "note"], rows)

    section(f"Top arm by {a.subgroup}: rule 8", [a.main], subgroup_body)

    def cross_body(r: np.random.Generator) -> list[str]:
        both = pd.concat([runs[x] for x in a.cross_model])
        numbers["rule9"] = result = an.cross_model(both, a.primary, model)
        if not result:
            return ["No other model answered.", ""]
        twins = sorted(m for m in result if m.split(":")[1] == model.split(":")[1])  # the main model, another route
        others = {m: v for m, v in result.items() if m not in twins}
        lines: list[str] = []
        notes: list[str] = []
        call0 = both[both["call"] == 0]
        if others:
            holds = all(v["top_matches"] for v in others.values())
            lines.append(
                f"{'HOLDS ACROSS MODELS' if holds else 'DOES NOT HOLD'}. "
                + "; ".join(f"{m}: tau {v['kendall_tau']:+.2f}, top {v['top_arm']}" for m, v in others.items())
            )
        for m in twins:
            api, cli = (an.per_persona(call0[call0["model"] == x], a.primary) for x in (m, model))
            numbers[f"rule9_same_model.{m}"] = diff = an.interval((api - cli).mean(axis=1).to_numpy(float), r, n_boot)
            v = result[m]
            lines.append(
                f"CLI vs API, same model: {m} - {model} = {_fmt(diff)}, tau {v['kendall_tau']:+.2f}, top {v['top_arm']}"
            )
            notes += [
                f"CLI vs API, same model ({m} minus {model}, per persona over the arms, call 0): {_fmt(diff)}; "
                f"noise threshold {noise:.2f}.",
                "",
            ]
        rules[9] = "; ".join(lines)
        arms = len(set(main["arm"]) & set(pd.concat([runs[r] for r in a.cross_model[1:]])["arm"]))
        pairs = arms * (arms - 1) // 2
        rows = [[m, v["kendall_tau"], v["top_arm"], v["top_matches"]] for m, v in result.items()]
        intro = (
            f"Call-0 arm means against {model}. With {pairs} arm pairs tau moves in steps of {2 / pairs:.2f} "
            f"(one swapped pair: {1 - 2 / pairs:.2f}), so it describes agreement of order, not a test."
        )
        return [*_table(["model", "Kendall tau", "top arm", "same top arm"], rows, intro), *notes]

    section("Across model families: rule 9", [a.main], cross_body)

    def per_model_body(r: np.random.Generator) -> list[str]:
        x, y = a.recall
        pooled = pd.concat([runs[n] for n in dict.fromkeys((a.recall_run, *a.cross_model, *a.per_model))])
        old = json.loads(a.earlier.read_text("utf-8")) if a.earlier else {}
        then = a.earlier.parent.name if a.earlier else ""

        def unless_no_noise(ok: bool, threshold: float) -> bool | None:
            return None if np.isnan(threshold) else bool(ok)

        def verdict(ok: bool | None) -> str:
            return "n/a" if ok is None else "yes" if ok else "no"

        rows = []
        for m in dict.fromkeys((model, *(m for n in a.per_model for m in cfg.runs[n].models))):
            d = pooled[pooled["model"] == m]
            call0 = d[(d["call"] == 0) & d["arm"].isin(cfg.runs[a.main].arms)]
            if call0.empty:
                continue
            (top, _), (second, _) = an.ranking(call0, a.primary)[:2]
            lead = an.paired(call0, a.primary, top, second, r, n_boot)
            own = an.noise(d[d["arm"].isin(a.noise_arms)], a.primary)
            beyond = unless_no_noise(lead.mean > own, own)
            entry: dict[str, object] = {"top": top, "second": second, "gap": lead, "noise": own}
            entry["gap_beyond_noise"] = beyond
            recall, shown, within = d[d["arm"].isin(a.recall)], "not run yet", "n/a"
            if not recall.empty:
                diff = an.paired(recall, a.primary, x, y, r, n_boot)
                ok = unless_no_noise(abs(diff.mean) < own, own)
                entry |= {"recall": diff, "recall_within_noise": ok}
                shown, within = _fmt(diff), verdict(ok)
            elif m == model and "rule2.difference.mean" in old:  # main's recall test ran only in the earlier version
                diff = an.Interval(*(old[f"rule2.difference.{k}"] for k in ("mean", "low", "high", "n")))
                earlier_noise = old["noise_threshold"]
                ok = bool(abs(diff.mean) < earlier_noise)
                entry |= {"recall": diff, "recall_within_noise": ok, "recall_from": then}
                shown, within = f"{_fmt(diff)}, {then}", f"{verdict(ok)} ({then}, noise {earlier_noise:.2f})"
            numbers[f"per_model.{m}"] = entry
            own_text = "n/a" if np.isnan(own) else f"{own:.2f}"
            rows.append([m, f"{top} > {second}", _fmt(lead), own_text, verdict(beyond), shown, within])
        head = ["model", "top two", "gap, paired [95% CI]", "noise", "gap > noise", f"{x} - {y} [95% CI]"]
        intro = (
            "Reported only; never changes the recommendation (PREREG-v3 amendment, 12 Dec 2026). Gap: top minus "
            f"second of the model's call-0 arm means on {a.primary}. Noise: the model's own SD of call 1 - call 0 "
            f"over {', '.join(a.noise_arms)}, / sqrt 2. Recall: within noise if its absolute mean is below the "
            "model's noise."
        )
        return _table([*head, "within noise"], rows, intro)

    section("Per model: noise and recall test", [a.main], per_model_body)

    before = _earlier(cfg)
    head = [f"Rule {k} ({name}): {rules.get(k) or before.get(k, 'not run yet')}" for k, name in RULES.items()]
    if not rules.get(3, "PASS").startswith("PASS"):
        head.insert(0, head.pop(2))  # PREREG rule 3: a failed sanity check is said first
    numbers["rules"] = {str(k): v for k, v in rules.items()}
    flat: dict[str, Any] = {}
    for key, value in numbers.items():
        _flat(key, value, flat)
    out = [f"# {cfg.report.title}", "", cfg.report.preamble, "", *(f"- {line}" for line in head), "", *md]
    return "\n".join(out), flat, _chart(main, a.primary, by, small, rng("chart"), n_boot)


def _chart(main: pd.DataFrame, item: str, by: str, small: int, rng: np.random.Generator, n: int) -> Figure:
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot()
    if main.empty:
        ax.text(0.5, 0.5, "main not run yet", ha="center")
        return fig
    arms = [arm for arm, _ in an.ranking(main, item)]
    groups = [("all", main)]
    for lv in sorted(main[by].dropna().unique()):
        d = main[main[by] == lv]
        groups.append((f"{by[2:]} = {lv:g}{' (exploratory)' if d['persona_id'].nunique() < small else ''}", d))
    for k, (label, d) in enumerate(groups):
        means = an.arm_means(d, item, rng, n)
        x = np.arange(len(arms)) + (k - len(groups) / 2) * 0.12
        ys = [means[arm] for arm in arms]
        err = [[i.mean - i.low for i in ys], [i.high - i.mean for i in ys]]
        ax.errorbar(x, [i.mean for i in ys], yerr=err, fmt="o", capsize=2, label=label)
    ax.set_xticks(range(len(arms)), arms)
    ax.set_ylabel(f"{item}, mean with 95% CI (axis cut)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def write(cfg: Config, personas: list[Persona]) -> list[str]:
    """Write the three outputs; return leak hits instead of writing if there are any."""
    raw = cfg.study.results / "raw"
    records = {name: list(load(cfg, raw / f"{name}.jsonl").values()) for name in cfg.runs}
    markdown, numbers, fig = build(cfg, records, personas)
    text = json.dumps(numbers, indent=1, sort_keys=True)
    hits = [h for p in sorted(raw.glob("*.jsonl")) for h in find(p.name, p.read_text("utf-8"), {**SECRETS, **PRIVATE})]
    hits += find("RESULTS.md", markdown, {**SECRETS, **PRIVATE}) + find("results.json", text, {**SECRETS, **PRIVATE})
    if not hits:
        cfg.study.results.mkdir(parents=True, exist_ok=True)
        (cfg.study.results / "RESULTS.md").write_text(markdown + "\n", encoding="utf-8")
        (cfg.study.results / "results.json").write_text(text + "\n", encoding="utf-8")
        fig.savefig(cfg.study.results / cfg.report.chart, dpi=150, metadata={"Software": None})
    return hits
