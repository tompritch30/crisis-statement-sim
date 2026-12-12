# crisis-statement-sim

A US appliance maker's new air fryer has overheated and caught fire in some homes. The CEO has four possible public statements and wants to know which one to lead with. This repo tests the four on 100 simulated US households that own an air fryer, recommends one, and checks how far that recommendation can be trusted.

Every result here comes from language models answering as survey personas, not from real people.

## The answer

**Lead with statement 4, the recall and halting shipments today**, as long as the company can actually stop sales today and has a remedy ready.

- It came top on every model I ran: Claude Sonnet 5.5 and Haiku 5.5, GPT-6 Luna and GPT-6.1 Terra, and Gemini 3.8 Flash and 3.5 Flash-Lite.
- The recall is what does the work. In v2, with the recall already in the news story for both, accountability and recall tied (80.0 and 79.8), so the CEO can borrow statement 1's tone of taking responsibility, with legal sign-off, as long as the recall leads.
- A holding statement and a flat denial were run as checks on the setup. The denial came last in every version, as it should, and on every model except GPT-6 Luna.

The four statements are Accountability (S1), Transparency (S2), Independent review (S3) and Recall (S4). Holding (C0) and Denial (N) are the two checks.

## How it got here

It went through three versions, and each one fixed what the last one showed.

1. **v1** gave each persona demographics from the US home energy survey plus one assigned line on trust in big business. Recall won clearly, but a pilot showed the model was reading that one line straight back. It explained 90 to 97% of the trust answers, where in human data a person's attributes explain about 19% (DECISIONS v2-19).
2. **v2** replaced the assigned line with real attitudes. Each household is matched to the most similar respondent in the 2024 General Social Survey, and that person's own answers become the persona's views. Recall still won, by more than the noise. But persona fields still explained 89% of the trust answers, and with no persona at all the model gave the same order.
3. **v3** kept those personas and replaced the 0 to 100 scores, which bunched on 60, 70 and 80, with fully labelled answers a real person could give ("Definitely not" to "Definitely will"). It also ran the same study on other model families, to see whether the ranking is a Claude habit.

Each version's checks were written down and committed before its runs: [PREREG](docs/PREREG.md), [PREREG-v2](docs/PREREG-v2.md), [PREREG-v3](docs/PREREG-v3.md). Every choice and what I rejected is in [DECISIONS](docs/DECISIONS.md).

## What v3 found

Full numbers: [results/v3/RESULTS.md](results/v3/RESULTS.md).

The main measure is an action index from three answers: will you check whether your unit is affected, will you contact the company, and what will you do with the air fryer in the next 24 hours. Each is scored 0 to 4, averaged with equal weights fixed in advance, and shown as 0 to 100.

| Statement | Action index (Claude Sonnet 5.5, 100 personas, asked twice) |
|---|---|
| Recall | 61.6 |
| Accountability | 59.5 |
| Transparency | 58.3 |
| Independent review | 58.1 |
| Holding | 57.9 |
| Denial | 55.0 |

- **Same top statement on every model, but very different strengths.** Action index by model (100 personas, one call each):

  | Model | Recall | Accountability | Transparency | Independent review | Holding | Denial |
  |---|---|---|---|---|---|---|
  | Claude Sonnet 5.5 (CLI) | 61.3 | 59.2 | 58.2 | 58.3 | 58.2 | 54.8 |
  | Claude Sonnet 5.5 (API) | 66.8 | 65.4 | 61.2 | 60.7 | 60.8 | 56.9 |
  | Claude Haiku 5.5 | 48.8 | 43.3 | 39.5 | 40.3 | 38.5 | 34.2 |
  | GPT-6 Luna | 66.4 | 65.3 | 59.9 | 63.2 | 59.9 | 61.8 |
  | GPT-6.1 Terra | 80.2 | 61.8 | 58.2 | 58.2 | 54.9 | 54.0 |
  | Gemini 3.8 Flash | 84.2 | 80.0 | 68.7 | 65.8 | 58.9 | 56.6 |
  | Gemini 3.5 Flash-Lite | 68.8 | 53.9 | 50.2 | 49.1 | 50.3 | 47.4 |

  Recall is first on all seven. How far ahead it is depends on the model: about 2 points over accountability on Claude Sonnet, 15 to 18 on GPT-6.1 Terra and Gemini Flash-Lite. Levels differ too, from Haiku's cautious 34 to 49 to Gemini Flash's 57 to 84, so the absolute numbers say more about the model than about owners. Sonnet through the CLI was the most uniform of all (spread between personas 2.6 on the holding statement, against 4 to 12 elsewhere).
- **The recall does the work, on every model.** Each model also answered with "the company has announced a recall" already in the news story, for accountability and recall only. Then the two tie on all six models, within each model's own noise. GPT-6.1 Terra is the clearest case: an 18.5-point lead for recall drops to 0.0. Each model also answered statements 1 to 4 a second time, to measure its own noise, and recall's normal lead beats that noise only on GPT-6.1 Terra (18.5 against 5.2) and Gemini Flash-Lite (14.8 against 7.0). Table: "Per model: noise and recall test" in RESULTS.
- **On Sonnet alone the gap is small.** Recall leads accountability by 2.2 points, inside the noise of 3.0, so on this measure alone the two are too close to call. The recall test, now run on every model, carries the recommendation.
- **Labelled answers made the model pick a safe default.** On Sonnet through the CLI (main, call 0) nearly every answer was "Probably will" for checking (97%), "Might or might not" for contacting (94%) and "Stop using it until I hear more" (91%). On the other models the most common contact answer covered only about 38 to 78%. The statements differ only in the few answers that leave the default. That cured the round-number bunching but squeezed the gaps, which is a known way LLM survey answers go wrong (too little variety).
- **The caricature is still there.** Persona fields explain 83% of the trust answers, against about 19% in people. So trust the ranking, not the spread of opinion. With no persona at all Sonnet still put recall first and the denial last (recall 59.0, accountability 58.3, holding 58.3, denial 51.7, 25 calls each), and its answers to accountability and holding were identical on every call, so the ranking is largely the model's own view.
- **The denial puts the most loyal owners off acting the most.** Its effect grows with confidence in big companies, the same as in v2. Owners with a great deal of confidence put accountability narrowly first, but that group is 17 personas, so it's a hint.
- **The Claude CLI route matters a little.** Sonnet over the API scored 3.6 points higher across the board than Sonnet through the Claude Code CLI, which adds its own context to each prompt, but put the statements in a similar order with the same winner.

v3 ran the main study, the no-persona run and the cross-model runs. The recall, demographics and placebo runs were not repeated in v3 (my decision, 12 Dec, PREREG-v3 amendment), so v2's results stand for those checks, and the planned Claude Opus run was dropped.

## What I'd do next

The main flaw is that stated intentions are cheap, so the model picks the safe answer. Next I'd ask about actions that cost something, like paying for a replacement now or switching brand, so the persona's money and situation actually matter, and check the results against real recall response rates or a small panel of real owners.

## How it works

1. **Personas** (`personas.py`, `make personas`). 100 households from the 2024 US home energy survey (RECS) that use an air fryer weekly, drawn by survey weight. Each is matched to a 2024 GSS respondent by nearest neighbour on age, income, region, household size, education, race and ethnicity, and children (Gower distance, each donor used at most twice). The persona text is a fixed first-person template, with the household facts and then one line per attitude in the survey question's own wording. Party is stored for checks and never shown to the model.
2. **Prompts** (`prompt.py`). One statement per call in a fresh context, so a persona never sees or compares the others. The persona answers seven questions in one JSON reply, gut reaction first. Option order is reversed for half the personas.
3. **Providers** (`providers.py`). One interface, `ask(system, user, schema) -> Reply`, with adapters for the Claude Code CLI and the Anthropic, OpenAI and Gemini APIs, each with its native structured output and default sampling. API keys come only from environment variables, and the CLI never sees them.
4. **Runs** (`run.py`). Every reply is cached and appended to `results/v3/raw/<run>.jsonl`. An interrupted run resumes, and refuses to if the prompt, the model settings or the provider version changed. `--max-usd` stops a run at a spending cap.
5. **Analysis and report** (`analysis.py`, `report.py`, `make results`). The pre-registered rules, rebuilt offline from the raw replies.

The whole brief lives in `study.toml`: the statements, the news story, the questions, the persona template, the models and the runs. A different brief is a different `study.toml`.

## Runs and cost (v3)

| Run | What | Calls | Route |
|---|---|---|---|
| main | 6 statements x 100 personas x 2 | 1,200 | Claude Sonnet 5.5, Claude Code CLI |
| none | 4 statements x 25, no persona | 100 | same |
| cross-anthropic | 6 x 100, Haiku 5.5 and Sonnet 5.5 | 1,200 | Anthropic API |
| cross-api | 6 x 100, GPT-6 Luna, GPT-6.1 Terra, Gemini 3.8 Flash, Gemini 3.5 Flash-Lite | 2,400 | OpenAI and Gemini APIs |

The API runs cost about $8.00 in total (Anthropic $3.69, Gemini $2.19, OpenAI $2.11), with no failed replies. That includes the second calls and recall tests on the five cheaper models (about $2.33). Model ids, prices and effort settings are in `study.toml`, checked against the providers' pricing pages on 12 Dec 2026.

## Limits

- Stated intentions, not behaviour. Real recall response is far lower than any number here.
- The GSS answers are real, but they belong to a similar person, not the household itself. 84 donors from a pool of 571 cover the 100 households.
- Every model answered the same prompt and personas, so agreement across models shows the ranking isn't one model's habit, not that it matches people.
- The v2 and v3 checks were written after v1 had answered, so they test the changes, not the recommendation afresh.

## Reproduce

The main runs need a logged-in Claude Code CLI (`claude`), and the cross-model runs need `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY`.

```sh
uv sync --extra providers
make test
make personas      # downloads RECS and GSS, checks both SHA256s, rebuilds data/personas_v2.jsonl
make estimate      # calls and cost per run and model
uv run python -m statement_sim run main --max-usd 8
make results       # offline, from results/v3/raw
```

Replies are cached, so a run whose records already exist does nothing. To rerun one, move `results/v3/raw/<run>.jsonl` aside. A run also refuses to resume under a different CLI version.

v1 and v2 are frozen under `results/v1/` and `results/v2/`, and each rebuilds byte for byte from its tag.

## How it was built

I built it with Claude Code agents, with every step reviewed by an agent that didn't write it. Lint, strict types, a secret scan and tests run on every commit and in CI. [docs/AGENT-LOG.md](docs/AGENT-LOG.md) records what each agent did.
