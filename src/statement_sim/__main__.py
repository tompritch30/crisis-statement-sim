"""`python -m statement_sim personas | estimate | run | report`. Only `run` calls a model."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from statement_sim import config, personas, providers, report, run


def _verified(path: Path, source: config.Source) -> Path:
    """`path` if its SHA-256 is the pinned one; a changed download is refused before it is parsed."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source.sha256:
        raise SystemExit(f"{path}: SHA-256 {digest} is not the pinned {source.sha256}; refusing to parse it")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="statement_sim")
    parser.add_argument("--config", type=Path, default=Path("study.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("personas", help="build the personas from the pinned RECS csv and GSS zip")
    p.add_argument("recs_csv", type=Path)
    p.add_argument("gss_zip", type=Path)
    sub.add_parser("estimate", help="calls and estimated cost per run")
    r = sub.add_parser("run", help="run one named run for each of its models that has a key")
    r.add_argument("name")
    r.add_argument("--max-usd", type=float, default=None, help="stop when this session's spend, all models, reaches it")
    r.add_argument("--workers", type=int, default=4)
    sub.add_parser("report", help="write results/ from the raw replies, offline")
    args = parser.parse_args(argv)
    cfg = config.load(args.config)

    if args.command == "personas":
        src = cfg.personas.sources
        recs, gss_zip = _verified(args.recs_csv, src["recs"]), _verified(args.gss_zip, src["gss"])
        gss = personas.read_gss(gss_zip, src["gss"].member, list(cfg.personas.attitudes))
        built, meta = personas.build(cfg, personas.load_air_fryer_households(recs), gss)
        meta["sources"] = {k: s.model_dump() for k, s in src.items()}
        cfg.study.personas.write_text("".join(x.model_dump_json() + "\n" for x in built), encoding="utf-8")
        meta_path = cfg.study.personas.with_name(cfg.study.personas.stem + "_meta.json")
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: meta[k] for k in ("donor_pool", "distinct_donors", "distinct_attitude_profiles")}))
        return 0

    people = personas.load_personas(cfg.study.personas)
    if args.command == "estimate":
        total = [0, 0.0]
        for name in cfg.runs:
            per_model = run.estimate(cfg, name, people)
            calls, usd = sum(c for c, _ in per_model.values()), sum(u for _, u in per_model.values())
            total = [total[0] + calls, total[1] + usd]
            print(f"{name}: {calls} calls, ~${usd:.2f} estimated")
            for model, (c, u) in per_model.items():
                print(f"  {model}: {c} calls, ~${u:.2f}")
        print(f"all runs: {total[0]} calls, ~${total[1]:.2f} estimated (prices in study.toml; verify before running)")
        return 0
    if args.command == "report":
        hits = report.write(cfg, people)
        for hit in hits:
            print(f"refusing to write results: {hit}", file=sys.stderr)
        return 1 if hits else 0

    for model, (calls, usd) in run.estimate(cfg, args.name, people).items():
        print(f"{args.name} {model}: {calls} calls, ~${usd:.2f} estimated")
    budget = run.Budget(args.max_usd)
    for model in cfg.runs[args.name].models:
        try:
            provider = providers.make(model, cfg.models[model])
        except providers.MissingKeyError as exc:
            print(exc, file=sys.stderr)
            continue
        started = time.monotonic()
        try:
            kept = run.run(cfg, args.name, provider, people, budget=budget, workers=args.workers)
        except run.BudgetExceededError as exc:
            print(
                f"stopped: {exc}. Finished cells are saved; rerun with a higher --max-usd to resume.", file=sys.stderr
            )
            return 3
        failed = [k for k, rec in kept.items() if rec.answer is None]
        print(
            f"{model}: {len(kept)} cells in {(time.monotonic() - started) / 60:.1f} min, "
            f"${budget.spent:.2f} spent this session, {len(failed)} without a valid answer"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
