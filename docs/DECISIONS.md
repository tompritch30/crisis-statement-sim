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
