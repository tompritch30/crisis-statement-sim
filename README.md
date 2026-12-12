# crisis-statement-sim

A US appliance maker's new air fryer has overheated and caught fire in some homes. The CEO has four possible public statements and wants to know which one to lead with. This repo tests the four on 100 simulated US households that own an air fryer, recommends one, and checks how far the recommendation can be trusted.

Every result here comes from a language model role-playing survey personas, not from real people.

**A new brief is a new `study.toml`.** The statements, the news story, the questions and their scales, the persona text, the models and the runs all live in that one file; the code only loads it, builds personas, renders prompts, calls models, checks replies and analyses them.

## v1 result (frozen)

v1 recommended statement 4 (recall the affected units, halt shipments today). It came first on "check your unit or contact the company" (79.2 of 100, +12.6 over the holding statement), by more than the run-to-run noise, and held when reworded. Once a recall was in the news story for every statement, statements 1 and 4 were within the noise of each other: the recall does the work, not its wording. Full numbers: [results/v1/RESULTS.md](results/v1/RESULTS.md).

## Why v2

A review of v1 found two weak points: the code was larger than the job (about 4,400 lines), and the personas were caricatures. Each v1 persona carried demographics from an energy survey plus one assigned line on trust in big business. A pilot showed that line alone explained 90-97% of the variance in trust answers (in human data, persona attributes explain about 19%; DECISIONS v2-19), and every low-trust persona answered 2 or 3 out of 10.

v2 keeps the same 100 households, frame and questions, and replaces the assigned trust line with real attitudes: each household is matched to a respondent in the 2024 General Social Survey (GSS), and that person's own answers on confidence in major companies, confidence in the press, trust in people and business leaders' motives become the persona's attitude lines. The attitudes keep their real correlations with each other and with demographics. Party is stored for checks but never shown to the model.

## v2 result

Rules fixed before the main run: [docs/PREREG-v2.md](docs/PREREG-v2.md). Full numbers: [results/v2/RESULTS.md](results/v2/RESULTS.md).

**Recommendation: lead with statement 4**, provided the company can stop sales today and has a remedy ready. On "check your unit or contact the company" (0-100) the personas scored statement 4 at 77.8, accountability 74.0, transparency 71.0, independent review 68.2, the holding statement 66.3 and the denial 61.9. Statement 4's lead over statement 1 (+3.7, 95% CI +3.0 to +4.5) is above the run-to-run noise (2.86).

- **The recall does the work.** With the recall in the news story for both, statements 1 and 4 tie (80.0 and 79.8), so the CEO can use statement 1's tone as long as the recall leads.
- **The denial is the one to avoid.** It is the only statement that lowers action against the holding statement (-4.5), while nudging trust up (+0.1). Its effect grows with confidence in major companies (slope -4.8 per step, CI -6.3 to -3.2): it works best on the owners who trust companies most.
- **Checks that passed:** the denial came last, the ranking is the same at every level of confidence in companies, personas add spread (SD 3.7 with no persona, 5.2 with demographics, 5.8 with attitudes), and an irrelevant line shown to half the personas changed nothing.
- **The check that failed:** real attitudes did not end the caricature. The persona fields still explain 89% of the variation in trust answers, against a ceiling of 93% and about 19% in comparable human data (Suchecki and Flores 2026, a different measure; DECISIONS v2-19). So trust the ranking, not the spread of opinion.
- **Not run yet:** the same study on OpenAI and Gemini models (rule 9), which needs API keys; one command, about $1.34.

## v3 (results pending)

v2's main measure was a 0-100 number labelled only at the ends, and answers bunched on 60, 75 and 80. v2's persona lines are survey sentences the model reads straight back (trust R² 0.887 against about 0.19 in human data).

v3 keeps v2's frame, statements and personas, and changes two things. The measures are fully labelled 5-point items (check your unit, contact the company, trust, buy again), answered with the label and scored 0-4; the primary outcome is an action index, the mean of check, contact and what you'll do with the air fryer, 0-100, with equal weights fixed in `study.toml`. And a new persona mode, backstory, writes each donor's real answers as a plain past experience instead of a survey sentence (rule 10 tests whether that lowers the read-back). The cross-model runs add Claude Haiku 5.5 and Opus 5.5, the Anthropic API (including Sonnet 5.5 itself, to measure the CLI's added context), two OpenAI and two Gemini models.

Rules fixed before any v3 call: [docs/PREREG-v3.md](docs/PREREG-v3.md). Decisions: [docs/DECISIONS.md](docs/DECISIONS.md) (v3 rows). `make estimate`: 7,300 calls, about $28.68, per model per run. Results: pending, in `results/v3/`.

## How v2 works

1. **Personas** (`personas.py`, `make personas`). v1's 100 RECS 2024 air-fryer households (same seed, same draw), each matched to a GSS 2024 donor by nearest neighbour on age band, income band, region, household size, education, race/ethnicity and children at home (Gower distance, equal weights, each donor used at most twice). Tenure is shown but not matched on: the GSS asks it of a different part of its sample than TRUST. The persona text is a fixed first-person template: the RECS facts, then one line per attitude in the GSS item's own wording. Match statistics and attitude shares against the weighted GSS: `data/personas_v2_meta.json`.
2. **Prompts** (`prompt.py`). Byte for byte v1's prompt except the person block (a test rebuilds v1's prompts from the `v1` tag and compares). The same frame for every arm, one statement per call, structured answers checked strictly against the question list; option order alternates by persona.
3. **Providers** (`providers.py`). One interface, `ask(system, user, schema) -> Reply`, with adapters for the Claude Code CLI (as in v1), and the Anthropic, OpenAI and Gemini APIs through their official SDKs, each with its native structured output and default sampling. Each model's effort or thinking setting and token limits are in `study.toml`. API keys come only from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY`; a model whose key is missing is skipped, and the CLI never sees them.
4. **Runs** (`run.py`). Every reply is cached and appended to `results/raw/<run>.jsonl`; an interrupted run resumes, and refuses to resume if the prompt, the model settings or the provider version changed.
5. **Analysis and report** (`analysis.py`, `report.py`, `make results`). The nine PREREG-v2 rules: the recommendation (lead over the noise and a paired interval excluding 0), recall held constant, the denial lowest, whether the denial's effect changes with confidence in major companies, how much persona fields explain trust (against a shuffled control), spread by persona mode, the placebo line, the top arm by confidence group, and agreement across model families.

## Runs and cost

| Run | Arms | Personas x calls | Persona text |
|---|---|---|---|
| pilot-full, pilot-demographics | C0, S4, N | 20 x 1 | full; demographics only |
| main | S1-S4, C0, N | 100 x 2 | full |
| recall | S1, S4 with the recall in the facts | 100 x 1 | full |
| demographics | S1, S4, C0, N | 100 x 1 | demographics only |
| placebo | S1, S4 | 100 x 1 | full, plus one irrelevant line for a seeded half |
| none | S1, S4, C0, N | 25 calls | no persona |
| cross-model | S1-S4, C0, N | 100 x 1, on OpenAI and Gemini | full |

`make estimate` prints, from the code's own estimator: 3,420 calls, about $12.54 (2,220 on Claude Sonnet 5.5 through the CLI, about $11.20; 1,200 on the two other model families, about $1.34). Prices and the OpenAI and Gemini model ids in `study.toml` must be checked before a paid run. `--max-usd` stops a session once its spend, across all its models, reaches the cap.

## Layout

- `study.toml`: the brief as data.
- `src/statement_sim/`: `config.py` (loads `study.toml`), `personas.py`, `prompt.py`, `providers.py`, `run.py`, `analysis.py`, `report.py`, `leaks.py` (secret and private-path scan), `__main__.py` (`python -m statement_sim personas | estimate | run | report`).
- `tests/`: real RECS and GSS rows as fixtures; fakes only at the model boundary.
- `data/personas_v2.jsonl` and its meta file (v3 uses the same personas); `results/v3/` for v3 replies and results.
- `results/v1/`, `results/v2/`: earlier results and raw replies, frozen as files.
- `docs/`: v1 plan and pre-registrations (v1, v2, v3), decisions (v1 to v3), agent log, engineering rules, research notes.

## Reproduce

v1, byte for byte: `git checkout v1 && uv sync && make results`. v2, byte for byte: `git checkout v2 && uv sync && make results` (it writes `results/`, which matches `results/v2/` here).

v2:

```sh
uv sync                     # add --extra providers for the API adapters
make test
make personas               # downloads RECS and GSS, checks both SHA256s, rebuilds data/personas_v2.jsonl
make estimate
uv run python -m statement_sim run main --max-usd 8   # needs a logged-in Claude Code CLI (or API keys)
make results                # offline, from results/raw
```

## Limits

- One model family so far: every number is Claude Sonnet 5.5. The no-persona run gives the same order at similar levels (statement 4 at 75.4, statement 1 at 72.2, 25 calls each), so the ranking is largely the model's own view of the statements; the personas change how strongly, and for whom, not which statement wins. The cross-model run (rule 9) is built to test this and has not been run.
- The v2 rules were written after v1 had answered on the same model and prompt, so they test the persona change, not the recommendation afresh.
- Stated intentions, not behaviour. Real recall response is far lower than any simulated number here.
- The GSS donor answers are real, but they belong to a similar person, not the household itself. The donor pool is the 571 GSS 2024 respondents who answered all four attitude items and every match field; 84 donors cover the 100 households.
- The Claude CLI adds its own context to each call (an account reminder, the date, working folder and model name), identical across arms; the API adapters send only our prompt.
- Answers cluster on round numbers, so a few points can mean a few personas moving one notch.

## How it was built

Built with Claude Code agents, each step reviewed by one that didn't write it. Lint, strict types, a secret scan and tests run on every commit and in CI. [docs/DECISIONS.md](docs/DECISIONS.md) logs every choice with what was rejected and why; [docs/AGENT-LOG.md](docs/AGENT-LOG.md) records what each agent did.
