# Pre-registration, v2 (written 12 Dec 2026, before any v2 call)

v1 (tag `v1`, `results/v1/`) recommended statement 4 and found that personas shifted levels but read as caricatures: one assigned trust line explained 90 to 97% of the trust answers, where real people sit nearer 20%. A 120-call pilot on v1 code showed the persona effects were real (low-trust personas discount every statement; the denial persuades high-trust ones) but over-determined. v2 changes only the persona block: each of v1's 100 households is matched to a real GSS 2024 respondent whose answers fill four attitude lines (confidence in major companies, confidence in the press, general trust, whether business profits at people's expense). Frame, statements, questions and model are as in v1. Everything below is fixed before the main run; any later change is logged in DECISIONS with its date and marked as such in RESULTS.

## Runs (study.toml)
pilot-full and pilot-demographics (C0, S4, N x 20 personas, 1 call): checks parsing and cost only; nothing in them changes a rule. Then main (6 arms x 100 x 2 calls), recall (S1-recall, S4-recall x 100), demographics (S1, S4, C0, N x 100, no attitude lines), placebo (S1, S4 x 100, an irrelevant line for a seeded half), none (4 arms x 25, no persona). cross-model (other providers) runs only if keys are added; it is reported if run and never changes the recommendation rules.

## Rules
Primary measure: check or contact, 0 to 100. Noise threshold: SD of (call 1 minus call 0) pooled over S1 to S4 in main, divided by sqrt 2, as v1 rule 3. Intervals: 95% percentile bootstrap over personas, 2,000 resamples.

1. Recommendation. The arm with the highest main mean on the primary measure is recommended if its mean lead over the second arm exceeds the noise threshold and the paired persona-bootstrap 95% interval of (top minus second) excludes 0; otherwise the top two are "too close to call" and the recommendation rests on rule 2.
2. Recall held constant. Mean (S4-recall minus S1-recall). Within the noise threshold means the recall, not the wording, drives statement 4's lead, as in v1.
3. Sanity. The denial N has the lowest main mean on the primary measure. If not, the report says so first.
4. Persona effects kept. Per persona, contrast (S1 minus N) on the primary measure (main, calls averaged). Slope of that contrast on confidence in major companies (1 great deal, 2 only some, 3 hardly any): predicted negative (the denial persuades confident personas more, so their S1 minus N gap is larger). Passes if the slope's interval excludes 0 in the predicted direction. Same test reported, not gated, for S4 minus N and S4 minus S1, and on trust.
5. Less caricature. Variance share: R squared of trust (answers centred on their arm mean, main, the two calls averaged per persona) on the four attitude fields plus the match fields. Passes if below 0.6 and above the 95th percentile of the shuffled-attributes control. Also reported: the persona-id R squared from the two calls (the ceiling any persona fields could reach), R squared minus the shuffled mean, and the extra R squared the attitudes add beyond the match fields. v1's value for comparison: 0.90 to 0.97.
6. Personas add spread. Between-persona SD of the primary measure on the four shared arms: passes if full (main, call 0) exceeds demographics. none is reported alongside.
7. Placebo. Difference in differences of the placebo line (placebo run vs main call 0, line vs no line) on the primary measure: passes if its absolute value is below the noise threshold.
8. Robust by subgroup. The top arm within each level of confidence in major companies. Reported as "same in every group" or names the group that differs; groups under 30 personas are indicative.
9. Cross-model (only if run). Kendall tau of arm means against main, and whether the top arm matches, per model. Reported; "holds across model families" only if every model's top arm matches.

## If rules fail
No re-tuning of personas, prompts or thresholds before the deadline. A failure is reported as the finding: rule 5 failing means the personas are still caricatures; rule 4 failing means real attitudes did not change how statements compare; rule 7 failing means personas react to irrelevant detail. The email states which rules passed.
