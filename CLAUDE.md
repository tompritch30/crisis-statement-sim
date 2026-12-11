# crisis-statement-sim

One-off take-home study: test four CEO crisis statements on 100 simulated personas by prompting a model, recommend one, and show how confident we are. Not a platform: keep it small.

Read `CONTEXT.md` (terms), `docs/ENGINEERING.md` (rules) and the newest entry in `docs/AGENT-LOG.md` before changing anything. Study design (audience, personas, prompts, outcomes, checks) is fixed in `docs/PLAN.md` and `docs/DECISIONS.md`; change it only through a logged decision.

## Commands (run inside WSL, repo root)

```sh
uv sync                           # install
uv run pytest -q                  # tests
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests scripts .claude/hooks
uv run lefthook install           # once per clone
uv run lefthook run pre-commit    # the full local gate
```

## Layout

- `src/statement_sim/llm.py`: the `Backend` seam (`complete(CompletionRequest) -> Completion`), `ClaudeCliBackend`, `AnthropicApiBackend`, `CachedBackend`.
- `src/statement_sim/personas.py`: RECS 2024 loader, weighted sample, trust assignment, persona text, sample-vs-RECS table.
- `src/statement_sim/stimulus.py`: arms, the shared frame, questions and reply schema (`build_prompt`).
- `src/statement_sim/responses.py`: `Answer`, `Action`, typed `Failure`, strict `parse_reply`.
- `src/statement_sim/runner.py`: runs cells with bounded concurrency, retries once, appends every call to `results/raw/<run>.jsonl`, resumes.
- `src/statement_sim/stats.py`: pure numpy confidence checks (clustered bootstrap, shift vs control, spread, repeat agreement).
- `scripts/make_personas.py` (`make personas`), `scripts/probe_context.py` (`make probe`).
- `tests/`: behaviour tests; `tests/fakes.py` holds the only fake (`FakeBackend`); `tests/fixtures/` ten real RECS rows.
- `data/personas.jsonl`, `data/personas_meta.json`, `data/sample_vs_recs.csv`: the committed sample.
- `data/raw/` (RECS CSV, `make data`), `data/cache/` (model reply cache) and `data/usage.jsonl` (one line per real call): gitignored.
- `.claude/`: skills, guard hook, `PROVENANCE.md`.

## Rules

- Rules live in `docs/ENGINEERING.md`; pre-commit enforces lint, types and tests.
- Skills: `tdd`, `grilling` (owner present) or `grill-plan` (owner away), `implement`, `code-review`, `codebase-design`, `domain-modeling`.
- One commit per study step, on main, after a review by an agent that didn't write it. Agents don't push; the lead does.
- Never print, log, cache or commit secrets. `ANTHROPIC_API_KEY` comes from the environment.
- Real model calls cost money or quota: go through `CachedBackend`, start with one tiny call, check `data/usage.jsonl`.
- Log what you built and decided in `docs/AGENT-LOG.md` (dated entry) before you finish.

## Commits

Conventional Commits, checked by the commit-msg hook: subject only, at most 50 characters, no body. One commit per study step, so history reads as the study, one line per step. End with the trailer:

```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```
