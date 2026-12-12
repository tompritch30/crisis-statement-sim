# Decisions

Each real choice I made, why, and what I rejected, with changes of direction marked. The tags (`row 8`, `v2-19`, `v3-4`) are what the README, the pre-registrations and the code comments cite. Sources are in [research/PRIOR-ART.md](research/PRIOR-ART.md).

The four statements are Accountability (S1), Transparency (S2), Independent review (S3) and Recall (S4). Holding (C0) and Denial (N) are the two controls.

## v1 (11 Dec)

### Before building

**Audience** `row 1`\
US households that own an air fryer, because the statement's job is getting units out of kitchens. People act on ~6% of recalls announced by press release vs ~50% with direct notice (CPSC), and households are the only audience with a public sampling frame. I rejected investors, regulators and retail buyers, who act through a share price, the law or private data.

**What "resonates" means** `row 2`\
Whether an owner stops using the air fryer and contacts the company, with trust and buying again as secondary. I rejected liking or sentiment because the CEO needs behaviour.

**Persona source** `row 3`\
100 air fryer households from the 2024 US home energy survey (RECS), sampled by survey weight. It's public and asks about air fryers. I rejected LLM-invented personas and PersonaHub because invented personas flatten and caricature.

**Persona format** `row 4`\
A short first-person backstory from the household's survey fields. I rejected lists of labels ("65+, Republican") because they push stereotypes.

**One statement per call** `row 5`\
All four statements in one prompt would bring order bias, and they would bleed into each other.

**What I claim** `row 6`\
The ranking and how stable it is, with segment differences as hints only because the cells are small. I rejected exact percentages as forecasts, because LLM panels rank messages reasonably but overstate effect sizes several-fold.

### Changes to the plan before the build

**An outcome every statement can earn** (pivot)\
Only Recall announces a recall, so "act on the recall" would make it win by construction. The primary outcome became "stop using it today and contact the company", with no recall in the incident facts. A second run puts the recall in the facts for all four statements, so the recall is separated from its framing.

**Fallback if stopping saturates**\
After a fire report almost everyone may stop. So a rule set before the pilot says that if Holding already gets 80% or more stopping, the 0 to 100 "check my unit or contact the company" item becomes primary. Otherwise stopping stays primary, because only Recall gives owners something to check. If outcomes disagree, stopping decides and a trust gap over 1 point is named as a trade-off.

**Benchmarks that aren't independent**\
The model was trained on the same crisis communication literature, so agreement with it counts as consistency only. Denial stays as a sanity row for the same reason. A no-persona "PR expert" run is a core check, because if it ranks the statements the same way the personas added nothing.

**Value number**\
How many units leave kitchens depends on the channel more than the wording. So I gave channel advice and a risk table worked from CPSC response rates, and dropped an invented "units out of kitchens" figure.

**Fair, reproducible arms**\
Every arm gets one frame, no arm label appears in a prompt or cache key, and word counts are logged. Answer order alternates by persona. Trust was assigned 50/50 and balanced by age, because drawing it at random breaks realistic combinations. Raw replies are committed and `make results` rebuilds every number offline.

**CLI isolation**\
`claude -p` could leak context or swap models, and identical prompts would collide in the cache. So a probe call came first, the served model is checked on every reply, and the cache key holds the arm and call index.

**Scope cut**\
I cut about 3,900 calls and 9 checks to about 1,900 calls and 5 checks. That dropped the Opus run, a duplicate arm, an "evaluating a recall" variant, Holm correction, ICC, a combined arm and two subgroups. A small Sonnet vs Opus pilot went with it before it ran, so every study call used Sonnet 5.5.

**Unmet needs**\
Free text is coded for what owners still need, and a fifth statement is written from it and tested.

**One model family**\
Only one provider was available, so this is a stated limitation.

### During the build

**Free-text position** `row 7`\
I added a gut-reaction item and a `free_text_first` switch, and the pilot ran both orders. Free text before a scale gave more realistic answers in one study ([research/PROMPTING.md](research/PROMPTING.md), section C), but free text before the choice can harden it. A rule set before the pilot keeps free text first only with more spread between personas, fewer stock PR phrases, and Holding under 80% stopping.

**What the CLI adds to each call** `row 8`\
Accepted and disclosed. Even with our own system prompt and no tools, `claude -p` adds an account reminder, an environment block (folder, OS, date, model name) and, on Haiku, an identity line. The text is identical across arms and says nothing about the statements, so it can't favour one. I rejected the API (no key was available) and running inside an agent session (far more added context).

### After the pilot

The 60-call pilot ([results/v1/pilot_summary.md](../results/v1/pilot_summary.md)) found stopping saturated, with Holding at 90 to 100%. The personas barely differed, which is the collapse towards the average the literature warns about. Recall winning was known before the first call, so the useful outputs became the framing ranking once a recall is given, and what owners still need.

**Primary outcome** `row 9`\
The 0 to 100 "check whether my unit is affected or contact the company" item, because the rule set before the pilot said so. Breaking that rule after seeing data is worse than a flawed item, and the item's bias towards Recall is handled by row 10. I rejected an ordinal score over the five actions, since personas used only one or two.

**Two headline comparisons** `row 10`\
The four statements as written, and the four with the recall held constant in the facts. In the second every statement leaves owners something to check, so it compares framing alone and leads the framing advice.

**Free text first** `row 11`\
Chosen by the row 7 rule. Holding was less saturated (90% vs 100% stopping) and Denial had more spread (SD 6.6 vs 2.1).

**No-persona arm** `row 12`\
One extra pilot arm with no persona, for Holding and Recall. If both means are within 3 points and both SDs within 2 points of the persona arms, the personas are decoration and I say so. I rejected raising effort and rewriting personas as interviews, because that would be tuning until I liked the answer.

**Past-experiment replay** `row 13`\
Cut. It isn't about this client's case, and the model has almost certainly read the paper.

**Rank stability** `row 14`\
The winner must also lead by more than the call-to-call noise, and gaps are shown in points. With answers this consistent a 3-point gap wins almost every resample, so I rejected rank stability alone.

**Effort** `row 15`\
Stays low, because it was set before the pilot and changing it now would be tuning.

### Clarifying the pre-registration (while `main` was running)

Eight rules could be read two ways, and I settled them before the other runs had data. `main` was about 90% done and visible, so rules 2, 7 and 8 were settled with part of it seen, and each takes the plain reading.

| Rule | Reading used |
|---|---|
| 1 | Effects vs Holding for S1 to S4 only. |
| 2 | Ranking uses personas with all four S1 to S4 answers. Per-arm tables use every valid answer. |
| 3 and 4 | The noise rule applies to the recall-constant winner too. |
| 5 | Rewording passes if the reworded top two keep their order, or their gap is within the rule 3 threshold. |
| 6 | Persona means and SDs are over personas, no-persona ones over calls. |
| 7 | "N is lowest" means strictly lowest, so a tie fails. |
| 8 | Trust is compared paired by persona. |
| Subgroups | "Indicative" under 30 personas. 65 counts as 65+. |

### Rewording texts (written after `main`, before any rewording call)

`main`'s top two were Recall and Accountability. Each got one rewording with the same meaning, no new facts and a similar length.

| Arm | Original | Reworded |
|---|---|---|
| S4-rw | We're recalling the affected units and halting shipments today. We're also checking whether other models are affected. | As of today we're recalling the units that may be affected and have stopped shipping them. We're also looking at whether any of our other models have the same problem. |
| S1-rw | People trusted us to make a safe product. We fell short, and I take responsibility for how we respond and make this right. | Our customers relied on us for a safe product. We didn't deliver that, and it's on me to make sure we respond properly and put it right. |

### After the main runs

With the recall in the facts, all four statements sit inside the noise threshold of each other. Answers cluster on round numbers, so a lead of a few points means some personas moved up one notch. In every arm the free text asks the same three things (is my unit affected, how do I get a refund or replacement, what caused it).

**Free-text coding** `row 16`\
A keyword codebook, checked against one model pass on 60 random answers, with agreement reported per need. Rules are transparent and testable, so I rejected a model pass on all 600.

**Fifth statement** `row 17`\
S5 is Recall plus how to check your unit and what affected owners get. Recall and S5 run fresh together, 100 personas each, so the comparison isn't across runs. The unmet need is the clearest finding in the free text, and it turns "which statement" into "what to add to it".

**How S5 is judged** `row 18`\
Set before running. S5 wins on check or contact by construction, so it's judged on trust and buy again, paired by persona. It counts as better if the mean difference is at least 0.5 point on the 0 to 10 items and its 95% bootstrap interval excludes 0.

**How results are shown** `row 19`\
Noise rule first, rank stability second, and a histogram so the round-number clustering is visible. Rank stability looks strong only because the model is so consistent.

S5 text, frozen before running.

"We're recalling the affected units and halting shipments today. You can check whether your unit is affected by entering its serial number on our website or calling our helpline, and every affected owner can choose a full refund or a free replacement. We're also checking whether other models are affected."

### Clarifying rows 17-18 (after the fifth-statement run)

Written after the run was seen. Neither item passed, so neither reading changes the verdict. S5 counts as better only if both trust and buy again pass, and with the mean at 0.5 or more "excludes 0" means the interval's lower end is above 0. The pre-registration said 2 calls per persona, and the run used 1. A second call would measure call-to-call noise, which rule 3 already measures.

### Tidy-up after the results

Nothing here changes a number or a rule.

**Gallup reweighting** (not done)\
Results are reported by trust level instead. High- and low-trust personas differ by at most 2.32 points on S1 to S4, so reweighting to Gallup's 15% high trust moves any mean by at most 0.81 points and the ranking stays the same. Denial would rise by 1.99 points and still be lowest (from `results/v1/results.json`).

**Line-ending commit**\
Commit `8cbf3be` changed only line endings and file mode in `docs/PREREG.md` and `src/statement_sim/analysis.py`. `git diff --ignore-cr-at-eol 8cbf3be~1 8cbf3be` shows no changed line, so the pre-registration text is unchanged.

## v2, real attitudes and lean code (12 Dec)

v1 had 5,451 lines of Python and caricature personas. A 120-call pilot found that personas do interact with the statements and the ranking holds for high and low trust. But one assigned trust line explained 90 to 97% of the trust and buy again answers (about 19% in humans, see v2-19). v2 tests whether personas built from real attitude data change that. Its rules are in `docs/PREREG-v2.md`, fixed before any v2 call.

**v1 frozen** `v2-1`\
v1 lives at tag `v1` and rebuilds byte for byte, with its outputs in `results/v1/`. So the v1-only code could leave the tree, and Python went from 5,451 to 2,498 lines.

**One study file** `v2-2`\
`study.toml` holds the whole study, so a new brief is a new `study.toml`. The survey loaders stay in code, because a new survey source needs code anyway. I rejected constants in code and a second example config.

**Attitude source** `v2-3`\
The GSS 2024 cross-section, a public download pinned by SHA256. Real people's answers keep the real correlations between attitudes and with demographics. I rejected ANES and Pew (accounts needed), LLM-written backstories, and sampling from published marginals.

**Attitude items** `v2-4`\
Confidence in major companies (CONBUS) and the press (CONPRESS), general trust (TRUST), and BIZMONEY ("business leaders make money at the expense of ordinary people"). BIZMONEY is a second reading of how someone sees a CEO's motives, the trait the research ranks first for crisis reactions (Gallup; Dawar and Pillutla 2000). I rejected news and politics items, because CONPRESS covers media trust and NEWS was asked of too few respondents. Party is never shown to the model, because a party label invites caricature.

**Donor pool** `v2-5`\
The 571 of 3,309 respondents who answered all four items and the seven match fields. GSS asks tenure and TRUST on mostly different ballots, so matching on tenure too would cut the pool to 190. I rejected skipping missing fields, because donors compared on fewer fields are more often nearest by chance.

**Matching** `v2-6`\
Nearest-neighbour hot deck (as R `StatMatch::NND.hotdeck`) over seven demographic fields at equal weights, each donor used at most twice. Equal weights avoid a tuning knob, so I rejected learned weights and drawing among the nearest five.

**Putting the two surveys on one code** `v2-7`\
Education comes from GSS DEGREE, because it asks the same question as RECS (highest degree). I rejected years of school, which misplaces people who took more or fewer years to finish.

**Persona text** `v2-8`\
v1's facts, then one line per attitude in the GSS question's own words. I rejected spoken paraphrases (our words, which editorialise), names (they cue ethnicity and gender), hobbies (no study shows they help) and a past-recall line (it measures something else).

**Whose facts** `v2-8b`\
RECS asks race only of the householder, so the race line describes the household. I kept it so v2 stays comparable with v1 and race stays a match field.

**Persona modes** `v2-9`\
Full, demographics only, none, and a placebo that adds an irrelevant line to a seeded half. Half with and half without in one run gives a difference in differences against `main`, so drift between runs cancels.

**Prompt** `v2-10`\
Byte for byte v1's prompt except the person block, checked by a test against the `v1` tag. Any other difference would mix a prompt change into the persona change.

**Model access** `v2-11`\
One `ask` interface with adapters for the CLI, Anthropic, OpenAI and Gemini, on official SDKs only (v2-16). I rejected LangChain, LiteLLM and raw HTTP.

**Keys** `v2-12`\
Read from the environment and passed only to the SDK client, and tests check a key never reaches a log, the cache or a record. The CLI gets no API keys, so it bills the logged-in plan.

**Cost** `v2-13`\
Every reply records its cost, a run prints its estimate first, and `--max-usd` caps spend.

**Analysis** `v2-14`\
The nine PREREG-v2 rules as written, each a few lines of numpy and pandas tested on hand-worked data. Each report section has its own bootstrap seed, so adding a section changes no other number. I rejected a mixed model.

**Cut from v1** `v2-15`\
The needs coding, rewording, the fifth statement and the separate retest. Each answered a question v1 settled, and `main`'s second call replaces the retest.

**Supply chain and leaks** `v2-16`\
Locked hashes, pinned downloads, no `pickle`, and replies only ever parsed as JSON. A small tested secret scan runs before each commit and in CI, so I rejected gitleaks and detect-secrets as a new dependency.

**House rules that moved** `v2-17`\
Line length went from 110 to 120 so the formatter stops splitting lines. One test pins a prompt's SHA256, because the resume guard depends on it and a changed prompt must fail loudly.

**Cache and records** `v2-18`\
Every cache key and record carries a hash of the model's settings, and a resumed run refuses records made with other settings. A price change isn't a different experiment, so prices stay out of the hash.

**The human comparison for rule 5** `v2-19`\
Written after the v2 results. The source is Suchecki and Flores, *Answering the persona, not the person* (Nov 2026). Persona attributes explain 47-62% of synthetic answer variance there against 19% in humans, measured across many survey items, so it's a rough reference and the rule 5 threshold is unchanged.

**Cross-model size** `v2-20`\
Written after the v2 results, before any cross-model call. Kept at 100 personas, 6 arms and 1 call per model, so there's no deviation from the pre-registration. I rejected 30 personas, briefly committed and reverted once the estimate came in.

The matched personas are v1's 100 households in the same order. Their CONBUS and TRUST shares are within one standard error of the weighted GSS.

## v3, labelled measures and more models (12 Dec)

v2's primary measure was a 0 to 100 number labelled only at the ends, and answers bunched on 60, 70 and 80. v3 changes the measures and adds more models. Its rules are in `docs/PREREG-v3.md`, committed before any v3 call.

**v2 frozen** `v3-1`\
v2 lives at tag `v2` and rebuilds byte for byte, so its numeric-scale code left the tree. v3 writes to `results/v3/`.

**Items** `v3-2`\
Fully labelled 5-point items for check, contact, trust and buy again, answered with the label and scored 0 to 4. Fully labelled scales give more reliable answers than end-labelled ones (Krosnick and Presser 2010). Labels as answers keep the reply check exact. I rejected 0 to 100 with more anchors and 7 points.

**Primary outcome** `v3-3`\
An action index, the mean of check, contact and action, with equal weights fixed in config. Three action intentions are steadier than one. Equal (unit) weights hold up when there is no outside criterion to fit weights to (Dawes 1979), and fixed in config they can't be tuned later. Trust and buy again are attitudes, so they stay out.

**Backstory persona mode dropped before it ran** `v3-4`\
The plan was one hand-written first-person experience line per attitude, after Moon et al. (EMNLP 2024), who find narrative backstories match human answer distributions better than demographic prompts. I dropped it, and its rule 10, before the run, because those lines are wording we invented. The survey asked about confidence and never about experiences, and the companies line describes a product fault being sorted out, which is close to the scenario under test, so it could lead the answers.

**Models** `v3-6`\
Each model runs at the lowest reasoning it allows, as v1 and v2 ran Claude at low effort. I rejected gpt-5-mini and gemini-2.5-flash, which were shut down, and GPT-6.2 Sol, which rejects effort none.

**Same model by another route** `v3-7`\
Sonnet 5.5 through the API is paired with `main`'s call 0 and reported apart from the cross-model verdict. It measures what the CLI's added context (row 8) does, which is a different question from agreement between models.

**Prompt order and caching** `v3-8`\
The prompt is identical across models, and caching is taken only where it's automatic. The same prompt everywhere matters more than saving about $1.

**Estimate** `v3-9`\
`make estimate` prints each run's cost per model, so run sizes can be set against a fixed API balance.

**Free text** `v3-10`\
Kept in the raw replies and not scored. I deferred similarity scoring (it needs an embedding API) and rejected coding by a second model, which would add its opinion to the measure.

**Runs** `v3-11`\
Planned as v2's main, recall, demographics, placebo and no-persona runs plus three cross-model runs, with no pilots. Four of them were cut (v3-12). Failed replies are retried once and a run resumes at no extra cost, so I rejected a v3 pilot.

**Runs cut to finish in time** `v3-12`\
On 12 Dec, after main had started, I cut the recall, demographics, placebo and cross-claude runs to finish within the deadline (PREREG-v3 amendment). v2's results stand for the rules those runs feed (2, 6 and 7). The backstory run was already dropped (v3-4), and the Claude Opus 5.5 run went with cross-claude. v3 ran main, none, cross-anthropic and cross-api.
