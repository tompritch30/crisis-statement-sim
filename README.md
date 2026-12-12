# crisis-statement-sim

A US appliance maker's new air fryer has overheated and caught fire in some homes. The CEO has four possible public statements and wants to know which one to lead with. This repo tests the four on 100 simulated US households that own an air fryer, recommends one, and checks how far the recommendation can be trusted.

Every result here comes from a language model role-playing survey personas, not from real people.

## Recommendation

- Lead with statement 4, which recalls the affected units and halts shipments today. It came first on the main measure by more than the run-to-run noise, and stayed first when reworded.
- The recall does most of the work. When the news story already mentions a recall for all four statements, 1 and 4 are within the noise of each other, so announcing the recall matters far more than how it is worded.
- In the same message, tell owners how to check whether their unit is affected and what they get back (a refund or a replacement). Almost every simulated owner asked for both. Adding them to statement 4 nudged trust up only 0.36 out of 10, below the bar I set in advance, so I recommend it for the owners' sake, not because it scored.
- Reach owners directly. About 6% of owners respond to a recall announced by press release, against about 50% with direct notice (CPSC; sources in [docs/research/PRIOR-ART.md](docs/research/PRIOR-ART.md)).
- The cheapest real check before acting on this is a short panel of real owners reading statements 4 and 1.

## Result in brief

| Statement | Check unit or contact company (0-100) | vs holding statement |
|---|---|---|
| 4. Immediate action (recall, halt shipments) | 79.2 | +12.6 |
| 1. Accountability | 74.9 | +8.2 |
| 2. Transparency | 71.5 | +4.8 |
| 3. Independent scrutiny | 68.5 | +1.9 |
| Holding statement (baseline) | 66.6 | |
| Denial (should be last) | 60.7 | |

- Statement 4 leads by 4.3 points, more than the run-to-run noise (2.65), and stays ahead when the top two are reworded.
- With the recall already in the news story for all four, statements 1 and 4 are within the noise of each other. Most of statement 4's lead comes from the recall itself, not its wording.
- Almost every simulated owner, whatever they read, asks whether their unit is affected and about a refund or replacement. Adding both to statement 4 nudged trust up 0.36 out of 10, below the bar set in advance.

Full numbers, every check and its verdict: [results/RESULTS.md](results/RESULTS.md).

## How it works

1. **Personas** (`personas.py`). 100 households drawn by survey weight from the US Energy Information Administration's 2024 Residential Energy Consumption Survey (public domain), filtered to households that use an air fryer. Each becomes a short first-person profile written by code, not a model. Trust in big business is assigned half high, half low.
2. **Stimulus** (`stimulus.py`). The same fictional news story for every arm, then one statement per call. Arms: the four statements verbatim, a holding statement as the baseline, a denial as a sanity check.
3. **Runs** (`scripts/run_study.py`, `runner.py`, `llm.py`). Claude Sonnet 5.5 through the Claude Code CLI with our own system prompt, no tools and a JSON schema. Every reply is cached locally and committed in `results/raw/`.
4. **Analysis** (`analysis.py`, `stats.py`, `scripts/make_results.py`). The rules in [docs/PREREG.md](docs/PREREG.md), written and committed before the main run: paired effects against the holding statement, bootstrap over personas, a noise rule from a retest, a recall-held-constant rerun, a rewording check and a persona-free comparison.
5. **Free text** (`needs.py`, `scripts/check_needs.py`). A keyword codebook for what owners still want, checked against an independent model coder in and out of sample.

## Layout

- `src/statement_sim/`: `personas.py`, `stimulus.py` (arms, prompt, reply schema), `responses.py` (reply parsing), `llm.py` (Claude CLI backend and disk cache), `runner.py` (cells, retry, resume), `stats.py` (bootstrap, kappa), `analysis.py` (the PREREG rules), `needs.py` (free-text codebook).
- `scripts/`: `make_personas.py`, `run_study.py` and `check_needs.py` (the only model calls), `make_results.py` (offline).
- `tests/`: one file per module, real RECS rows as fixtures, a fake `claude` executable at the model boundary; `test_make_results.py` rebuilds the committed results byte for byte.
- `results/raw/`: every model reply; `results/`: `RESULTS.md`, `results.json`, the charts and the pilot summary.
- `docs/`: plan, pre-registration, decisions, agent log, engineering rules, research notes.

## Reproduce

```sh
uv sync
make results          # rebuilds every table and chart from results/raw, offline, no account needed
make test
```

To re-run from scratch: `make personas` (downloads the survey file and checks its SHA256), then `uv run python scripts/run_study.py <run>` and `uv run python -m scripts.check_needs <needs-check|needs-check-holdout>`. That needs a logged-in Claude Code CLI.

Tag `v1` holds the full build, including the agent tooling (guard hook, commit-message check, agent instructions and glossary) and the one-off scripts (pilot summary, CLI context probe) that are no longer in the tree.

## How the study changed along the way

[docs/DECISIONS.md](docs/DECISIONS.md) logs every choice with what was rejected and why, including the pivots: the original "would you stop using it" measure was saturated in the pilot, so the 0-100 measure took over by a rule written beforehand; a reviewer showed only statement 4 announces a recall, which led to the recall-held-constant rerun; and the plan was cut from about 3,900 calls to 1,900 after review. [docs/PLAN.md](docs/PLAN.md) is the plan as agreed before building.

The pre-registration was not edited after the main run. Commit `8cbf3be` (`chore: normalise line endings`) touched `docs/PREREG.md`, but it changed only its line endings and file mode, which `git diff --ignore-cr-at-eol 8cbf3be~1 8cbf3be` shows (no changed lines).

## Limits

- One model family. The persona fields come from an energy survey, so they say little about how someone reacts to a safety statement; removing the personas gave the same ranking.
- Answers cluster on round numbers, so a few points means a few personas moving one notch. Trust the direction more than the size of a gap.
- Stated intentions, not behaviour. Real recall response is far lower than any simulated number here.
- The CLI adds its own context to each call (an account reminder, plus the date, working folder and model name). It's identical across arms and the persona is told to ignore it, but it differs from a clean API call.

## How it was built

Built with Claude Code agents, one per step, each step reviewed by a separate agent that didn't write it, with an outside "step back" review at each gate and two rounds of critique on the plan before any code. Lint, strict types and tests run on every commit and in CI. The tests are there so every number stays reproducible from the committed replies and checkable against rules written in advance. [docs/AGENT-LOG.md](docs/AGENT-LOG.md) records what each agent did; [docs/ENGINEERING.md](docs/ENGINEERING.md) holds the rules they worked to.
