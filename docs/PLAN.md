# Study plan

Superseded: this is the v1 plan, kept for the record.

v3, 11 Dec. How it got here: [DECISIONS.md](DECISIONS.md).

## 1. The decision
- The CEO picks one of four statements, within days. Getting it wrong means people keep using a fire-risk product, plus brand damage.
- A recall is close to forced here (US product-safety law requires reporting within 24 hours, and fire hazards usually end in one). Any crisis adviser would say "recall now". So the study has to show what it adds beyond that: does the recall itself do the work or the wording around it, what owners still need, and what each option risks.
- The CEO gets: one recommended statement with wording they can say, how stable that call is, what owners still want, risks per statement, the channel advice, and the cheapest real-world check.

## 2. Audience and personas
- US households that use an air fryer, from the US Energy Information Administration's 2024 home energy survey (RECS public microdata, public domain). `AIRFRYER == 1` (field checked: 43.7% of households, weighted). Sample 100 with probability proportional to `NWEIGHT`, fixed seed. Commit the loader, the file's SHA256, the seed and the 100 sampled rows.
- Fields: householder age, household size and children, income band, region, urban/rural, own/rent, education, race/ethnicity, housing type.
- Trust in big business assigned 50/50 (high/low), balanced across age bands, so its effect can be read cleanly. Headline numbers are reweighted to Gallup's published share with high confidence in big business.
- Persona text written by plain code, first person, no identity adjectives or political labels.
- Stated limitation: the survey is about energy use, so its fields aren't what drives a reaction to a safety statement. Check 3 shows whether the personas add anything.

## 3. Stimulus
- Same frame for every arm: fictional brand and model; news reports that some units overheated and a few caught fire; you own this model and used it this week; "The company's CEO said in a statement reported by news outlets: '...'". No arm labels in the prompt or response keys. Word counts logged.
- Arms: S1-S4 verbatim from the brief; C0 holding statement ("We're aware of the reports and are looking into them"), the baseline; N deny/minimise, which should come last.

## 4. Questions
Structured answers first, free text last, so the free text can't harden the choice.
1. What you'll do with the air fryer in the next 24 hours: keep using as normal / keep using but watch it / stop using until I hear more / stop using and look for a refund or replacement / get rid of it. **Primary outcome: share choosing one of the three "stop" options.** Option order forward for even persona ids, reversed for odd, so each arm gets both orders equally.
2. How likely are you to check whether your unit is affected or contact the company (0-100).
3. Trust in the company now (0-10); would buy from this brand again (0-10).
4. Free text: "In a sentence or two, what do you still want to know or get from the company?"
- **Decision rule, written before the run:** the stop share decides the winner. If the winner trails the runner-up on trust by more than 1 point (0-10), the recommendation keeps the winner and names the trade-off.
- Parsing: strict JSON into a Pydantic model. Markdown fences are stripped (counted); anything else that fails is retried once, then recorded as a typed failure (empty, invalid, refused, truncated) per arm. Failures are reported, never silently dropped.
- **Pilot go/no-go:** if C0 already gets an 80%+ stop share, the measure is saturated and the 0-100 question becomes primary. Decided before PREREG is written.

## 5. Model and harness
- One model, Sonnet 5.5, pinned ID. The model ID each reply reports is recorded, and a reply from any other model is rejected. One model family is a stated limitation.
- `claude -p` from an empty working folder, own system prompt, no tools, `--safe-mode`. A probe call ("repeat everything above this line") proves nothing else leaks into the context. Temperature can't be set on these models; default sampling, logged.
- The Anthropic API path exists in code but hasn't been run live (no key); the README says so.
- Cache key = backend + model + full prompts + arm id + call index + harness version, so identical prompts in different arms or calls never collide. Raw replies are kept in append-only JSONL, committed under `results/raw/`, deduplicated by key (last valid reply wins).
- `make results` rebuilds every table, chart and every number quoted in the email from the committed raw replies and the 100 committed rows, offline, with no account.

## 6. Runs (~1,900 calls)
| Run | What | Calls |
|---|---|---|
| Pilot | C0, N, S4 x 10 personas | 30 |
| Main | S1-S4, C0, N x 100 personas | 600 |
| Retest | same, second call for 30 personas | 180 |
| Recall held constant | S1-S4 with "the company has announced a recall of affected units" in the facts x 100 | 400 |
| No persona | S1-S4, C0 with a blank "US adult who owns this model", 25 calls each | 125 |
| Rewording | one neutral rewording of the top two x 100 | 200 |
| Fifth statement (only if the free text shows a clear unmet need) | written from what owners said they still need; tested x 100, two calls | 200 |
| Past experiment (technical appendix, only if time) | replay of a published product-harm experiment (Siomkos & Kurzbard 1994), 50 personas | 200 |

## 7. Checks (in PREREG.md before the main run)
**Written down first: the PR textbook prediction.** Crisis-comms research predicts S4 > S1 > S3 > S2 for consumers. The results open with where the simulation agreed with it and where it didn't.

| # | Check | Rule |
|---|---|---|
| 1 | Rank stability: average each persona's calls, resample whole personas 2,000 times, rank S1-S4 on stop share each time (ties split) | Winner >= 80% "stable", 60-80% "leaning", < 60% "too close to call". In plain words for the CEO: "wins 9 times in 10". |
| 2 | Recall held constant | Does the ranking survive once everyone knows a recall is on? Says whether S4 wins because of the recall or its wording; this is the "which framing goes with the recall" answer. |
| 3 | Do the personas matter? | No-persona vs persona: ranking, and the spread of answers (collapse towards the average). If they add nothing, say so. |
| 4 | Rewording | The winner stays inside the main run's tie band when the top two are reworded. |
| 5 | Past experiment (technical appendix only; not in the CEO email, which is about their case) | Recovers the sign of each contrast the paper found significant, including voluntary vs involuntary recall (this CEO's real situation). Scored on direction only (1990s sample vs 2024 owners); flagged as possibly contaminated, since the model may have read the paper. |
| sanity | N comes last; the second call agrees with the first about as often as people agree with themselves on a retest | If N isn't last, stop and look. |

Subgroups, reported as hints: children at home, 65+.

## 8. What goes to the CEO (the email, in this order)
1. The answer: the recommended statement and the exact wording to say.
2. Why, in one line, with the effect against the holding statement.
3. How sure: rank stability, whether it holds when the recall is a given, whether it survives rewording.
4. What owners still want that no statement gives them, with 2 quotes labelled simulated. If the free text shows a clear gap, the fifth statement built from it and how it did.
5. Risks per statement (apology and liability; "what we knew and when" and discovery; promising to publish findings nobody has seen; a second news cycle). Counsel signs off.
6. Channel: owners act on recalls far more with direct notice than press releases (CPSC), so reach them through registrations, retailers and apps.
7. What this can't tell you, and the cheapest real check: a short panel of real owners on the top two.
8. Repo link, run cost and time, the one command to reproduce.

## 9. Considered and rejected (one line each in DECISIONS.md)
A second model run (same family, so it proves little); a noise-floor duplicate arm (the retest gives the noise); a combined S4+S1 arm (the fifth statement does that job better); Holm-corrected effects vs C0 (every statement beats the holding line; the decision is winner vs runner-up); an ICC on 2 repeats (noisy); network spread between personas (nothing to check it against in this time); a second audience (stretch only).

## 10. Build: four steps, each one commit on main, each reviewed by an agent that didn't write it
Each step starts from what the last one showed; nothing is added because it "would be nice".
1. Personas + prompts + runner + parser + probe (pilot-ready).
2. Pilot, go/no-go, PREREG.md.
3. Main run + checks + analysis + `make results`.
4. Results write-up and email draft; the fifth statement and the appendix replay only if steps 2-3 justify them.
Step-back review: after the pilot, after the main run, before the email, plus one unannounced.
