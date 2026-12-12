# Decisions

One row per real choice: what the evidence said, what I picked, what I rejected. Pivots stay in, marked. Sources are in [research/PRIOR-ART.md](research/PRIOR-ART.md).

At four points I ask a fresh model, briefed as a blunt outside consultant, to step back and say whether to pivot, research more or carry on. Its verdict and what I did about it are logged here. I can overrule it, with a reason.

## Before building (11 Dec)

| # | Decision | Picked | Rejected | Why |
|---|---|---|---|---|
| 1 | Audience | US households that own an air fryer | Investors, regulators, retail buyers | The statement's job is getting units out of kitchens. People act on ~6% of recalls announced by press release vs ~50% with direct notice (CPSC). It's also the only audience with a real public sampling frame. Investors react through a share price, regulators are a handful of people bound by law, buyers have no public data. |
| 2 | What "resonates" means | Whether an owner takes the safe action: stops using the air fryer and contacts the company. Trust and buying the brand again are secondary. | Liking or sentiment | The CEO needs behaviour, not applause. |
| 3 | Persona source | 100 households from the US Energy Information Administration's 2024 home energy survey (RECS) that use an air fryer, sampled by survey weight | LLM-invented personas; PersonaHub | Public domain, no sign-up, has an air fryer question. Invented personas flatten and caricature. |
| 4 | Persona format | Short first-person backstory written from the household's survey fields | Lists of labels ("65+, Republican") | Label lists push stereotypes. |
| 5 | Prompt | Fixed incident facts, then one statement per call | All four statements in one prompt | Order and position bias; statements bleed into each other. |
| 6 | Claims | Ranking and how stable it is. Segment differences reported as hints only (small cells). | Exact percentages as forecasts | LLM panels rank messages reasonably but overstate effect sizes several-fold. |

## Gate 1: consultant, after research (11 Dec)

Verdict: **carry on, but fix one confound first.**
- Only statement 4 announces a recall. If the outcome is "act on the recall", statement 4 wins by construction. The outcome has to be one all four statements can earn, and whether the incident facts mention a recall decides the winner.
- The stability checks show the model is consistent, not that it's right. A model reciting crisis-comms doctrine passes all of them. The literature benchmark is the same literature the model was trained on, so agreement isn't independent evidence.
- "Units out of kitchens" is driven by channel (direct notice vs press release), not wording. Don't present it as a simulated effect.
- Add a no-persona "PR expert" baseline as a core check. If personas rank the same as the expert, the personas added nothing.
- Cut the three-model pilot; spend the calls on the expert baseline.
- Segment flips on ~20 simulated over-65s are hints at most.

What I did:

| Point | Response |
|---|---|
| Outcome confound | **Pivot.** Primary outcome = "stop using it today and contact the company", which any statement can drive. Incident facts are fixed and say nothing about a recall, so whether a statement gives owners something to do is part of what's being tested. Extra check: rerun with a recall stated in the facts for all four. That separates "statement 4 wins because it announces a recall" from "it wins because of how it's framed". |
| Doctrine / benchmark not independent | Accepted. The literature comparison is described as consistency with past research, not validation. |
| Value number | Accepted. Worked out from CPSC response rates with the channel caveat, kept apart from the simulated results. |
| PR-expert baseline | Accepted, now a core check. |
| Cut model pilot | **Overruled in part.** I wanted the model chosen on evidence. Kept as a small pilot: 10 personas, 2 models (Sonnet 5.5, Opus 5.5), about 100 calls. Haiku dropped. |
| Segments | Accepted. Hints only. |

## Refute rounds on the plan (11 Dec)

Two reviewers per round, briefed as the company's FDE lead (validation) and as a cofounder thinking like the client. Plan v1 -> v2 -> v3 ([PLAN.md](PLAN.md)).

| Raised | Round | Decision |
|---|---|---|
| "Stop using it" will saturate: everyone stops after a fire report | 1 | Pilot go/no-go: if the holding statement already gets 80%+ stop share, the 0-100 question becomes primary |
| "Check whether your unit is affected" rewards the only statement that gives owners something to check | 2 | **Pivot back:** stop share is primary; checking is secondary |
| Outcomes may disagree (S4 on action, S1 on trust) | 2 | Rule written first: stop share decides; a trust gap over 1 point is named as a trade-off |
| A recall is close to forced, so the real question is the framing that goes with it | 1 | Recall-held-constant run kept as a core check; the email answers both |
| Statements differ in length, speaker and channel; arm labels could leak | 1 | One frame for all arms, no labels in prompts or keys, word counts logged |
| Option order bias | 1, 2 | Order forward for even persona ids, reversed for odd |
| Free text before the choice acts as reasoning | 1 | Structured answers first, free text last |
| Trust drawn at random breaks realistic combinations | 1 | Assigned 50/50, balanced by age; headline reweighted to Gallup |
| Deny control only shows the model knows denial is bad PR | 1, 2 | Kept as a sanity row, not counted as validation |
| No check against real people | 1 | Replay of a published product-harm experiment, scored on direction, incl. voluntary vs involuntary recall; flagged as possibly contaminated |
| What does the sim add beyond the obvious? | 2 | The PR textbook prediction is written down before the run; results open with where the sim agreed and where it didn't |
| `claude -p` may leak context or swap models; identical prompts collide in the cache | 2 | Probe call; served model ID checked on every reply; arm id + call index in the cache key |
| Offline reproducibility | 1, 2 | Raw replies committed; `make results` rebuilds every number offline |
| Overbuilt: ~3,900 calls, 9 checks | 2 | **Cut** to ~1,900 calls and 5 checks: dropped the Opus run, the duplicate arm, the "evaluating a recall" variant, Holm, ICC, the combined arm, two subgroups |
| Show what owners still need, then use it | 1, 2 | Free text coded for unmet needs; a fifth statement written from it and re-tested |
| Invented "units out of kitchens" number | 1 | Replaced by channel advice (direct notice vs press release) and a risk table |
| Second model family | 1, 2 | Not available (one provider); stated as a limitation |

## During the step 1 build (11 Dec)

| # | Decision | Picked | Rejected | Why |
|---|---|---|---|---|
| 7 | Free-text position | A second free-text item, `reaction` ("your gut reaction, in a sentence or two"), plus a `free_text_first` switch: on, it is asked before the structured answers; off (the default), after them and before "what do you still want". The pilot runs both and picks one. | Fixing the order now | Two pieces of evidence pull opposite ways. Prompting research ([research/PROMPTING.md](research/PROMPTING.md), section C): in one study, asking for free text before mapping to a scale gave more realistic answer distributions than direct numeric ratings. Refute round 1: free text before the choice acts as reasoning and hardens it. **Pilot criterion, written before the pilot:** keep free-text-first only if it gives more between-persona spread on the 0-100 and trust items and fewer stock PR phrases in the free text, with C0 not saturated (stop share under 80%); otherwise structured first. |
| 8 | What the CLI adds to each call | Accept and disclose. The probe shows `claude -p` adds an account reminder, an environment block (working folder, OS, date, model name) and, on Haiku, an agent identity line, even with our system prompt, no tools and `--safe-mode`. The system prompt tells the persona these describe the software, not the person. | API with our own key (none available); subagents (far more injected context) | The added text says nothing about the statements, and it's identical across arms, so it can't favour one statement. It's still a difference from a clean API call, so it's in the limitations. A results gate blocks any email-like string from reaching the committed replies. |

## Pilot and gate 2 (11 Dec)

Pilot: 10 personas x C0, N, S4 x both prompt orders, 60 calls, $0.43, no failures ([results/pilot_summary.md](../results/pilot_summary.md)).

What it showed:
- The stop share is saturated. The holding statement C0 got 100% (structured first) and 90% (free text first). The fire news makes everyone stop; the statement barely moves it.
- The personas barely differ: SD about 5 on the 0-100 item, trust 3-4 out of 10 everywhere, and near-identical free text. This is the collapse towards the average the literature warns about.
- The deny statement N lowers action (60-70% stop) and S4 raises it, so the instrument moves in the expected direction.
- Every persona, even under S4, asked the same things: is my unit affected, will I get a refund or replacement, how long.

Consultant (step back): carry on, with a narrower claim. "S4 wins" was known before the first call. The useful outputs are the framing ranking once a recall is a given, and what owners still need. Rank stability will flatter the result, because a model this consistent makes any gap look stable.

| # | Decision | Picked | Rejected | Why |
|---|---|---|---|---|
| 9 | Primary outcome | 0-100 "check whether my unit is affected or contact the company", as the rule written before the pilot says (C0 stop share >= 80%) | Keep the stop share; an ordinal score over the 5 actions (personas used only 1-2 of them, so it's saturated too) | Breaking a rule written in advance after seeing data is worse than a flawed item. Its known bias (only S4 gives owners something to check) is handled by #10. |
| 10 | Headline comparisons | (a) The four statements as written, for the brief's question. (b) The four statements with the recall held constant in the facts: here every statement leaves owners something to check, so the comparison is about framing. Both reported; (b) leads the framing advice. | (a) alone | Removes the S4 bias from the framing answer. |
| 11 | Prompt order | Free text first | Structured first | Criterion written before the pilot (row 7): C0 less saturated (90% vs 100% stop) and more spread on N (SD 6.6 vs 2.1). Stock-PR phrases: zero in both. |
| 12 | Extra pilot | One: a no-persona arm (C0 and S4, 10 calls each), rule written before running: if both arms' means are within 3 points and SDs within 2 points of the persona arms, the personas are decoration and we say so. | Effort medium; an interview-style persona rewrite | Those would be tuning until we like the answer. |
| 13 | Past-experiment replay | Cut | Keep as appendix | Not about this client's case, and the model has almost certainly read the paper. |
| 14 | Rank stability | Reported, but the winner must also lead by more than the call-to-call noise (SD of the difference between a persona's two calls, from the retest run). Gaps shown in points, not only as "wins x in 10". | Rank stability alone | With answers this consistent, a 3-point gap wins almost every resample; that's the model's consistency, not evidence. |
| 15 | Effort | Stays low | Raise it | Set before the pilot; changing it now would be tuning. |

## Clarifying the pre-registration (11 Dec, while `main` was running)

Writing the analysis code turned up eight places where the pre-registration could be read two ways. Settled here before the retest, recall-constant and no-persona runs had any data, and before rewording was written. `main` was about 90% done and visible, so rules 2, 7 and 8 were settled with part of it seen; the readings below are the plain ones, not chosen for a result.

| Rule | Reading used |
|---|---|
| 2 | Ranking and rank stability use personas with all four S1-S4 answers (a joint resample needs complete rows). Per-arm tables use every valid answer. Both counts are shown. |
| 3 / 4 | The noise rule applies to the recall-constant winner too; the stability word and the noise check are shown side by side. |
| 5 | Rewording passes if the reworded top two keep their order, or their gap (either way round) is at most the rule-3 threshold. |
| 6 | Persona means and SDs are over personas, no-persona ones over calls; "same ranking" compares those means. |
| 7 | "N is lowest" means strictly lowest; a tie fails. |
| 8 | Trust is compared paired by persona. |
| Subgroups | "Indicative" when the group has under 30 personas; 65 counts as 65+. |
| 1 | Effects vs C0 for S1-S4 only. |

## Rewording texts (11 Dec, written after `main`, before any rewording call)

`main` top two: S4 (79.2), S1 (74.9). One rewording each, same meaning and commitments, no new facts, similar length:

| Arm | Original | Reworded |
|---|---|---|
| S4-rw | We're recalling the affected units and halting shipments today. We're also checking whether other models are affected. | As of today we're recalling the units that may be affected and have stopped shipping them. We're also looking at whether any of our other models have the same problem. |
| S1-rw | People trusted us to make a safe product. We fell short, and I take responsibility for how we respond and make this right. | Our customers relied on us for a safe product. We didn't deliver that, and it's on me to make sure we respond properly and put it right. |

## Gate 3: consultant, after the main runs (11 Dec)

Verdict: **carry on**. The recall moves people and the wording barely does: once a recall is in the facts, all four statements sit at 79-82, inside the noise threshold. Answers cluster on round numbers (70/75/80), so "S4 by 4.3 points" means some personas moved one notch. The tight intervals measure one model agreeing with itself. The free text in every arm, S4 included, asks the same three things: is my unit affected, how do I get a refund or replacement, what caused it.

| # | Decision | Picked | Rejected | Why |
|---|---|---|---|---|
| 16 | Free-text coding | Deterministic keyword codebook (check my unit, refund or replacement, timeline, cause, other products, other), checked against one independent model pass on 60 random answers; agreement reported per need | A model pass on all 600 | Deterministic first: transparent and testable. The model pass only measures how far the rules can be trusted. |
| 17 | Fifth statement | S5 = S4 plus how to check your unit and what affected owners get. Run S4 and S5 together, fresh, 100 personas each, so the comparison isn't across runs. | Skip it | The unmet need is the clearest finding in the free text, and it turns "which statement" into "what to add to it". |
| 18 | How S5 is judged (set before running) | Not on check/contact: S5 wins there by construction. Judged on trust and buy-again, paired by persona: S5 counts as better if the mean difference is at least 0.5 point (0-10) and its 95% bootstrap interval excludes 0. Otherwise we say it changed what owners can do, not how they feel. | Judge on the primary | Avoids a win built into the wording. |
| 19 | How results are shown | Noise rule first, rank stability second. Add a histogram of the primary scores so the round-number clustering is visible. | Lead with rank stability | Rank stability looks strong only because the model is so consistent. |

S5 text (frozen before running): "We're recalling the affected units and halting shipments today. You can check whether your unit is affected by entering its serial number on our website or calling our helpline, and every affected owner can choose a full refund or a free replacement. We're also checking whether other models are affected."

### Clarifying rows 17-18 (11 Dec, after the fifth-statement run and the step 4 review)

Written after the run was seen. Neither item passed, so neither reading below changes the verdict.

| Point | Reading used | Why |
|---|---|---|
| Row 18, "better" | S5 counts as better only if both trust and buy-again pass: mean S5 minus S4 at least 0.5 point and the 95% interval's lower end above 0. If only one passes, the verdict is mixed and names each item. | Row 18 judges on trust and buy-again together. With the mean at 0.5 or more, "excludes 0" can only mean the lower end is above 0. |
| Run size | S4 and S5 run fresh together in one run (`fifth-statement`), 100 personas x 1 call each. PREREG "After the run" said 100 personas x 2 calls against the best statement. | Comparing within one run keeps run-to-run differences out (S4 gets new calls, not main's). A second call per persona would measure call-to-call noise, which rule 3 already measures. |

## Tidy-up after the final review (11 Dec)

Written after all results were in. Nothing here changes a number or a rule.

| Point | What I did | Why |
|---|---|---|
| Gallup reweighting (PLAN section 2; refute round 1, "Trust drawn at random") | **Not done.** Results are reported by trust level instead (RESULTS.md, Subgroups). | Trust was an assigned 50/50 factor. On S1-S4, high- and low-trust personas differ by at most 2.32 points (S1: 76.02 vs 73.70). Reweighting from 50% to Gallup's 15% high trust moves each mean by 0.35 times that gap, so by at most 0.81 points (S1), and the ranking stays S4 > S1 > S2 > S3. The denial row N has the largest gap (5.68, low trust higher) and would rise by 1.99 points, still the lowest arm. Computed from the trust subgroup means in `results/results.json`. |
| Model pilot | Gate 1 kept a small Sonnet-vs-Opus pilot ("Cut model pilot" row). Refute round 2 then cut the Opus run ("Overbuilt" row in the refute table), so it never ran. | Every study call, pilots included, used Sonnet 5.5 (`requested_model` in every `results/raw/` file). |
| Line-ending commit | Commit `8cbf3be` added `.gitattributes` and changed only the line endings and file mode (755 to 644) of `docs/PREREG.md` and `src/statement_sim/analysis.py`. | `git diff --ignore-cr-at-eol 8cbf3be~1 8cbf3be` shows no changed line in either file, so the pre-registration text is unchanged by it. |

## v2: real attitudes, lean code (12 Dec)

Why: a review of v1 found two weak points: about 4,400 lines of code for a narrowly scoped study, and the personas. A pilot (20 v1 personas, survey-worded attitude lines, S1/S4/N, 120 calls) showed the personas do interact with the statements (low-trust personas discount every statement; the denial persuades high-trust ones) and the ranking holds in both groups, but they are caricatures: one assigned trust line explained 90-97% of trust and buy-again answers (humans: about 19%, row v2-19), and low-trust personas always answered 2-3 out of 10. v2 asks whether personas built from real attitude data change that, with the same households, frame and questions. Rules: `docs/PREREG-v2.md`, fixed before any v2 call. Rows marked "review" were changed on 12 Dec after a fresh review of the first v2 draft, also before any call.

| # | Decision | Picked | Rejected | Why |
|---|---|---|---|---|
| v2-1 | v1 | Frozen at tag `v1` (`git checkout v1 && make results` rebuilds it byte for byte); its outputs, raw replies and personas moved to `results/v1/` as files | Keeping v1's code runnable next to v2 | Lets the v1-only code (needs coding, rewording, fifth statement, kappa, pilot summary, retest) leave the tree. Python went from 5,451 to 2,498 lines. |
| v2-2 | Where the study lives | One `study.toml`: frame, arms (incl. C0, N and the recall-constant variants), questions and scales (the JSON schema is built from them), persona template and attitude wording, pinned downloads, models with settings and prices, runs, analysis settings and rule thresholds, report title and chart name, retry count | Constants in code; a second example config | "A new brief is a new study.toml." The RECS and GSS loaders stay in code: a new survey source needs code, and the README says so. Config validation checks every run, arm, item and attitude a section names, that no run asks for more personas than exist, and that every arm the rules use is in the run they read. |
| v2-3 | Attitude source | GSS 2024 cross-section, Release 3a, NORC's public Stata zip (no account; URL and SHA256 `107c11ce...971b6f` in `study.toml` and the Makefile), read with `pandas.read_stata` straight from the zip; `personas` refuses a file whose SHA256 differs before parsing it | ANES, Pew ATP (accounts needed); an LLM-written backstory; sampling attitudes from published marginals | Real people's answers keep the real correlations between attitudes and with demographics, which is the remedy the persona literature supports (PERSONA-SOTA sections 1 and 3). |
| v2-4 | Items copied from the donor | CONBUS, CONPRESS, TRUST, and BIZMONEY ("business leaders make money at the expense of ordinary people", 5-point agree) | NEWS (how often R reads a newspaper), POLNEWS, CONSCI, POLVIEWS | BIZMONEY is a second, imperfectly correlated reading of how someone sees a CEO's motives, the trait the research ranks first for crisis reactions (Gallup; Dawar and Pillutla 2000). Media diet acts mainly through institutional trust, which CONPRESS covers, and NEWS was asked of too few of the same respondents (427 of the 882 who answered the other three before any match field). PARTYID is stored as D/I/R for checks only and never rendered: a party label in the text invites caricature. |
| v2-5 | Donor pool (review) | Cross-section respondents with a weight who answered all four items and the seven match fields: 571 of 3,309. Tenure is not a match field; it is still rendered from RECS. | Matching on tenure too (pool 190); Gower with missing fields skipped (pool 652) | GSS 2024 asks DWELOWN (tenure) on ballots 1-2 and TRUST (and CONBUS) on ballots 2-3 (cross-section counts: tenure 1,102 / 1,050 / 0, TRUST 0 / 458 / 488 by ballot), so requiring both kept only ballot-2 donors. Skipping missing fields would let some donors be compared on fewer fields, and those are more often nearest by chance. |
| v2-6 | Matching | Nearest-neighbour hot deck (as R `StatMatch::NND.hotdeck`): Gower distance over age band, income band, region, household size, education, race/ethnicity and children at home; ordinal fields scaled by range, nominal 0/1; equal weights; households matched in persona-id order (the weighted draw order), each taking the nearest donor used fewer than twice; ties broken by a seeded shuffle of donors | Draw among the 5 nearest by GSS weight (draft plan); learned or tuned weights; optimal assignment | Fixed by the brief; equal weights avoid a tuning knob. Result (review): 84 distinct donors, 32 personas share a donor with one other persona, 41 distinct attitude profiles; distance mean 0.051, quantiles 0 / 0 / 0.048 / 0.083 / 0.179, 33% exact; exact by field: region 100%, children 100%, race/ethnicity 99%, household size 84%, income band 78%, age band 74%, education 59%. |
| v2-7 | Putting the two surveys on one code (review) | Income: GSS `income16` codes go to the band holding their lower bound, so $90,000-109,999 counts as $50,000-99,999. Education from GSS DEGREE: 0 less than high school; 1 high school, or "some college" if EDUC is 13 or more; 2 associate's -> some college; 3 bachelor's; 4 graduate, the RECS bands. Household size and children: `hompop`/`childsinhh`, else the experimental-form versions. Region: GSS 2024 already uses the four census regions. | Years of school alone (<12, 12, 13-15, 16, 17+) | DEGREE matches the RECS question (highest degree); years of school misplace people with a degree reached in fewer or more years. RECS puts "some college, no degree" with associate's, so high school with 13+ years of school moves there. |
| v2-8 | Persona text (review) | v1's facts sentence by sentence (age, home, area, region, tenure, household and children, income, education, race and ethnicity), then one line per attitude: CONBUS, CONPRESS and TRUST in the GSS question's own words ("As far as the people running major companies are concerned, I have hardly any confidence at all in them."); BIZMONEY as "I strongly agree that business leaders make money at the expense of ordinary people." (one sentence per answer code). 117-151 words. | Spoken paraphrases ("I don't believe a big company until it's forced to tell the truth"); names; hobbies or other colour; a sampled "past recall experience" line | Paraphrases are our words, not the respondent's, and they editorialise. Names cue ethnicity and gender (the donor's sex is not the householder's). No study shows mundane detail helps, and the past-recall base rate measures something else. |
| v2-8b | Whose facts (review) | Age and education are the RECS respondent's; race and ethnicity are the householder's (RECS asks race only of the householder). The race line is kept, as in v1. | Dropping the race line | Keeping it keeps v2 comparable with v1 (only the attitude lines differ) and keeps race/ethnicity as a match field the donor is chosen on; the frame already tells the model not to make race the reason for a reaction. The persona speaks as the respondent, so when respondent and householder differ the race line describes the household, not necessarily the speaker. |
| v2-9 | Persona modes for the ablations (review) | `full`, `demographics` (v1 text without its trust line), `none` (v1's "I'm a US adult who owns this air fryer."), `placebo` (full plus "My favorite color is green." for a seeded half, 50 personas) | Placebo on every persona; a hobby line | Half with and half without in the same run gives a difference in differences against `main`, so drift between runs cancels. US spelling, as the personas are US adults. |
| v2-10 | Prompt (review) | Byte for byte v1's prompt except the person block: same instructions, user prompt, all six questions in v1's order (gut reaction, action, check/contact, trust, buy again, what you still want), same schema, and through the CLI the same system prompt v1 sent (instructions, the `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` line, then `<person>`). The API adapters drop the boundary line, as v1's API backend did. A test imports v1's prompt code from the `v1` tag and checks this for four cells, including that the only changed lines against v1's own persona text are inside `<person>`. | Dropping v1's "still want" question (first draft) | Any other difference would confound the persona change with a prompt change. |
| v2-11 | Model access (review) | One interface `ask(system, user, schema) -> Reply`; adapters for the Claude Code CLI (v1's isolation flags, served-model check), Anthropic, OpenAI (Responses API, strict JSON schema) and Gemini (`google-genai`, `response_json_schema`), official SDKs only, in an optional `providers` extra. Per-model settings in `study.toml`: Claude effort low on both the CLI and the API (v1's setting); OpenAI reasoning effort minimal; Gemini thinking budget 0 (supported by the pinned google-genai 3.9.0); max output tokens 8,192 on the APIs so reasoning cannot cut an answer. Named failures: refusal, truncated, `blocked` (Gemini blocked the prompt or returned no candidate), `context_exceeded` (Anthropic's stop reason, or a provider error saying the prompt is too long). | LangChain, LiteLLM or another wrapper; raw HTTP | Temperature is left at each provider's default (current Claude models reject it). The API adapters drop `minimum`/`maximum`/length bounds from the schema (Anthropic's structured output rejects them); the question text states the range and the reply check still enforces it. The CLI has no max-tokens flag, so its setting is recorded but not applied, as in v1. |
| v2-12 | Keys (review) | Read from the environment when a provider is made, passed only to the SDK client; reprs show the model id only; SDK exceptions are re-raised scrubbed and unchained. The CLI subprocess gets the environment without ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY and GOOGLE_API_KEY, so it bills the logged-in plan. | Keys in config or a `.env` the code reads | Tests check that a key never reaches a repr, an error, the cache, a raw record or the CLI's environment. |
| v2-13 | Cost (review) | Every reply records its cost (the CLI's own figure; for the APIs, tokens x the price table, with Anthropic cache writes and reads at their own prices); a run prints "N calls, ~$X estimated" first, from each model's expected output tokens; `--max-usd` caps spend across every model of one session and stops with a message and exit code 3 | A spend dashboard | `make estimate`: 3,420 calls, about $12.54, for every run in `study.toml`. Prices and the OpenAI and Gemini ids are marked "verify". |
| v2-14 | Analysis (review) | The nine PREREG-v2 rules as written, each on one line at the top of RESULTS.md: recommendation (lead over noise and paired CI excluding 0), recall held constant (paired S4-recall minus S1-recall vs noise), denial lowest, slope of S1-N on the CONBUS code with a bootstrap CI (S4-N, S4-S1 and trust reported), R² of trust per persona and arm on attitude plus match fields with a shuffled control, persona-id ceiling and the attitudes' added R², persona SD full vs demographics, placebo difference in differences vs noise, top arm per CONBUS level (groups under 30 marked indicative and exploratory; CONBUS = 1 has 17 personas), Kendall tau-b and top-arm match per other model | A mixed model; scipy for tau | Each is a few lines of numpy/pandas and is tested on hand-worked data. Each report section draws its bootstrap from its own seed (study seed + section title), so adding a section changes no other number. With 6 arms tau moves in steps of 0.13, which the report says. |
| v2-15 | Cut from v1 | The needs codebook and its model coder, kappa, rewording, the fifth statement, the separate retest run, the pilot summary, v1's report sections | Porting them | Each answered a v1 question that v1 settled. Main's second call replaces the retest. |
| v2-16 | Supply chain and leaks (review) | Official SDK package names only, `uv.lock` with hashes; `pickle` banned by ruff; downloads checked against pinned SHA256s and read only by pandas/csv readers; model replies only parsed as JSON, never run; `python -m statement_sim.leaks` scans for key patterns (sk-, sk-ant-, AIza, GitHub ghp_/github_pat_, AWS AKIA/ASIA, Bearer tokens, key assignments) on staged files in the pre-commit hook and on every tracked file in CI; the report also refuses to write if a raw reply or output holds a secret, an email or a local path | gitleaks or detect-secrets | No new dependency for a handful of regexes that are tested. |
| v2-17 | House rules that moved | Ruff line length 110 -> 120; one test pins a prompt's SHA256, against ENGINEERING.md's "no tests on exact prompt wording" | Keeping both | The resume guard depends on the hash, so a changed prompt must fail loudly. 120 keeps the formatter from splitting lines that read better whole, which matters under a line budget. |
| v2-18 | Cache and records (review) | Every cache key and raw record carries the harness version and a SHA256 of the model's settings (provider:model, effort, thinking budget, max output tokens); records also store the settings. A resumed run refuses records made with other settings. | Prices in the hash | A different effort or thinking budget is a different experiment; a price change is not. |
| v2-19 | After the v2 results: the 'humans ~0.2' comparison for rule 5 | Source: Suchecki and Flores, *Answering the persona, not the person* (Nov 2026): persona attributes explain 47-62% of synthetic answer variance against 19% in humans (ESS, Gemini 2.5 Flash and GPT-5-mini). It is a different measure from rule 5's (their variance is across many survey items), so it is a rough reference, not a threshold the 0.6 bar was derived from exactly. | Quoting it as like for like | Written after the results; the rule 5 threshold itself is unchanged. |
| v2-20 | After the v2 results, before any cross-model call: cross-model size | Kept at PREREG-v2's 100 personas x 6 arms x 1 call per model: `make estimate` gives about $1.34 for both models, inside a $5 cap (`--max-usd 5`). Trust R² per model is added as exploratory. | 30 personas (briefly committed, reverted once the estimate came in) | No deviation from the pre-registration on size. Rule 9 never changes the recommendation. |

Checks on the matched personas (`data/personas_v2_meta.json`, review rebuild):
- Same 100 RECS households as v1, in the same order (a test compares the DOEIDs with `results/v1/personas.jsonl`).
- CONBUS among the personas vs the weighted GSS 2024 cross-section: a great deal 17% vs 15%, only some 62% vs 61%, hardly any 21% vs 24%. TRUST: can trust 26% vs 25%, can't be too careful 62% vs 65%, depends 12% vs 11%. All within one standard error (about 4 points on a 25% share with 100 personas). BIZMONEY leans to agreement: strongly agree or agree 83% vs 68%.
- Gallup's party direction on big business (Republicans highest): weighted GSS R 19% > D 15% > I 12% with a great deal of confidence; personas I 27% > R 16% > D 4%. The persona split rests on a few personas per party and is not a check the 100 personas can pass or fail; the donors' answers are real.

## v3: labelled measures, backstory personas, more models (12 Dec)

Why: v2 left two weak points. Its primary measure was a 0-100 number labelled only at the ends, and answers bunched on 60, 75 and 80; survey practice is fully labelled scales, several items combined into an index with weights fixed in advance. And its attitude lines are survey sentences the model reads straight back (trust R² 0.887, against about 0.19 in human data). v3 changes the measures and tests a second persona rendering. Rules: `docs/PREREG-v3.md`, committed before any v3 call.

| # | Decision | Picked | Rejected | Why |
|---|---|---|---|---|
| v3-1 | v2 | Frozen at tag `v2` (local); its outputs and raw replies moved to `results/v2/` with `git mv`. `git checkout v2 && make results` rebuilds `RESULTS.md`, `results.json` and the chart byte for byte (checked with `cmp` on 12 Dec). v3 writes to `results/v3/`. | Keeping v2's numeric-scale code next to v3's | The scale kind is only needed to rebuild v2, which the tag does, so it left the code. |
| v3-2 | Items | Fully labelled 5-point items: check (next 24 hours), contact (next week; website, phone or email), trust (to put your safety first), buy again. Answered with the label word for word, scored 0-4 by position in `study.toml`; option order alternates by persona parity, as for action. Each item ends with action's "Give exactly one of these options, word for word:". | Keeping 0-100 with more anchors; 7 points; numbers as answers | Fully labelled scales give more reliable answers than end-labelled ones (Krosnick and Presser 2010). Labels as answers keep the reply check exact and make the score independent of the order shown. Five points match the action item. Repeating action's instruction per item keeps the frame byte for byte v2's. |
| v3-3 | Primary outcome | Action index: mean of check, contact and action (each 0-4) / 4 x 100, equal weights in `study.toml` `[analysis.index]`; every item reported too | Check alone; weights from a pilot or a factor analysis; trust or buy-again in the index | Three action intentions are steadier than one. Equal (unit) weights are the robust choice when there is no outside criterion to fit weights to (Dawes 1979), and fixed in config they cannot be tuned after the fact. Trust and buy-again are attitudes, not actions, so they stay separate. |
| v3-4 | Backstory persona mode | Same demographics sentence, then one hand-written first-person experience line per attitude, keyed by the donor's GSS code (14 lines in `study.toml`, next to the attitude lines): no survey wording, no party, no protected traits. A fifth persona mode alongside full, demographics, none and placebo. | Model-written backstories (Anthology generates them with a model); making it the default text | Moon et al. (EMNLP 2024) find narrative backstories match human answer distributions better than demographic prompts. Hand-written lines keep it deterministic and add no second model's opinion. v2-8 rejected paraphrases for the default text as our words, not the respondent's; here they are a separate mode tested against the default (rule 10). |
| v3-5 | Rule 10 comparison | Backstory run against main's call 0 on the same four arms, same fields and shuffled control as rule 5 | Comparing with rule 5's two-call value | Averaging two calls removes noise and raises R²; one call each over the same arms is like for like. |
| v3-6 | Models | cross-claude: Claude Haiku 5.5 and Opus 5.5 through the CLI, effort low. cross-anthropic: Claude Haiku 5.5 and Sonnet 5.5 through the API, effort low. cross-api: GPT-6 Luna and GPT-6.1 Terra (reasoning effort none), Gemini 3.8 Flash (thinking level low, its lowest) and Gemini 3.5 Flash-Lite (minimal). Ids and prices from the providers' pages, 12 Dec 2026. | gpt-5-mini and gemini-2.5-flash (shut down 11 Dec and 1 Dec 2026); GPT-6.2 Sol (dropped before any call; it also rejects effort none) | The lowest reasoning each model allows, as v1 and v2 ran Claude at low effort. Gemini 3 takes a thinking level, not a token budget, so `thinking_level` replaced `thinking_budget` in the config and the adapter. |
| v3-7 | Same model by another route | Claude Sonnet 5.5 through the API is paired with main's call 0 and reported in rule 9 as "CLI vs API, same model" (per persona difference over arms, with its interval, beside the noise threshold), outside the cross-model verdict | Counting it as one more model | It measures what the CLI's added context (account reminder, date, folder) does to the answers, which is a different question from agreement between models. |
| v3-8 | Prompt order and caching | Prompt order kept identical across models; provider prefix caching taken where automatic, not engineered. Cached input tokens (OpenAI `input_tokens_details.cached_tokens`, Gemini `cached_content_token_count`, Anthropic and CLI cache reads) are stored on each record and priced at the cache-read rate when `study.toml` has one, else at the input rate. | Reordering the prompt to put the shared text first | The same prompt across every model matters more than a saving of about $1. |
| v3-9 | Estimate | `make estimate` prints each run's calls and cost per model | One total per run | Run sizes can be set against a fixed API balance. |
| v3-10 | Free text | Kept in the raw replies, not scored | Semantic-similarity scoring against anchor texts (deferred: needs an embedding API); coding by a model judge (rejected: adds a second model's opinion to the measure) | The index rests on the labelled items. |
| v3-11 | Runs | main, recall, demographics, placebo, none, backstory, cross-claude, cross-anthropic, cross-api; v2's pilot runs left out | A v3 pilot | Every failed reply is recorded and retried once, and a run can be stopped and resumed at no extra cost. `make estimate`: 7,300 calls, about $28.68 (main $6.61; cross-anthropic $3.78; cross-api $4.44). |
