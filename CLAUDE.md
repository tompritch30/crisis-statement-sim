# crisis-statement-sim

One-off take-home study: test four CEO crisis statements on 100 simulated personas by prompting a model, recommend one, and show how confident we are. Not a platform: keep it small.

Read `CONTEXT.md` (terms), `docs/ENGINEERING.md` (rules) and the newest entry in `docs/AGENT-LOG.md` before changing anything. Study design (audience, personas, prompts, outcomes, checks) is fixed in `docs/PLAN.md`, `docs/PREREG.md` and `docs/DECISIONS.md`; change it only through a logged decision.

## Commands (repo root)

```sh
uv sync                           # install
uv run pytest -q                  # tests
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests scripts .claude/hooks
uv run lefthook install           # once per clone
uv run lefthook run pre-commit    # the full local gate
make results                      # rebuild results/ from results/raw, offline, no model call
```

## Layout

- `src/statement_sim/`
  - `llm.py`: the `Backend` seam (`complete(CompletionRequest) -> Completion`), `ClaudeCliBackend`, `AnthropicApiBackend`, `CachedBackend`.
  - `personas.py`: RECS 2024 loader, weighted sample, trust assignment, persona text, sample-vs-RECS table.
  - `stimulus.py`: the arms (S1-S4, holding statement C0, denial N, recall-constant, reworded, S5), the shared frame, questions and reply schema (`build_prompt`).
  - `responses.py`: `Answer`, `Action`, typed `Failure`, strict `parse_reply`.
  - `runner.py`: runs cells with bounded concurrency, retries once, appends every call to `results/raw/<run>.jsonl`, resumes.
  - `analysis.py`: PREREG rules 1-8 and the subgroups as pure functions over the kept replies.
  - `needs.py`: keyword codebook for what owners still want, and its agreement with a model coder.
  - `summary.py`: per-arm summary used by the pilot.
  - `stats.py`: pure numpy checks (clustered bootstrap ranking, paired shift vs control, mean interval, Cohen's kappa).
- `scripts/`: `run_study.py` (named runs, real model calls), `make_results.py` (`make results`), `make_personas.py` (`make personas`), `check_needs.py` (model coder pass on the codebook), `pilot_summary.py`, `probe_context.py` (`make probe`), `check_commit_msg.py` (commit-msg hook).
- `tests/`: behaviour tests; `tests/fakes.py` holds the only fake (`FakeBackend`); `tests/fixtures/` ten real RECS rows.
- `results/`: `raw/` (every model reply, committed), `RESULTS.md`, `results.json` and the charts, all rebuilt by `make results`.
- `data/personas.jsonl`, `data/personas_meta.json`, `data/sample_vs_recs.csv`: the committed sample.
- `data/raw/` (RECS CSV, `make data`), `data/cache/` (model reply cache) and `data/usage.jsonl` (one line per real call): gitignored.
- `.claude/`: `hooks/guard.py` (wired in `settings.json`) and `PROVENANCE.md`.

## Rules

- Rules live in `docs/ENGINEERING.md`; pre-commit enforces lint, types and tests.
- Skills: the reusable agent skills used while building (TDD, plan grilling, code review) live outside this repo; see `.claude/PROVENANCE.md`.
- One commit per study step, on main, after a review by an agent that didn't write it. Agents don't push; the author commits each reviewed step to main and pushes it.
- Never print, log, cache or commit secrets. `ANTHROPIC_API_KEY` comes from the environment.
- Real model calls cost money or quota: go through `CachedBackend`, start with one tiny call, check `data/usage.jsonl`.
- Log what you built and decided in `docs/AGENT-LOG.md` (dated entry) before you finish.

## Commits

Conventional Commits, checked by the commit-msg hook: subject only, at most 50 characters, no body. One commit per study step, so history reads as the study, one line per step. End with the trailer:

```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```
