# Results (v3)

Every number below comes from a language model answering as survey personas, not from people. Rules: docs/PREREG-v3.md.

- Rule 1 (recommendation): TOO CLOSE TO CALL (S4, S1): rests on rule 2. S4 - S1 = +2.17 [+1.25, +3.13] (n=100), noise threshold 3.02
- Rule 2 (recall held constant): not run in v3; v2: WITHIN NOISE: the recall, not the wording, drives the lead. S4-recall - S1-recall = -0.16 [-0.83, +0.50] (n=100), noise 2.86
- Rule 3 (denial lowest): PASS. Lowest on action_index: N (expected N)
- Rule 4 (persona effects kept): PASS. Slope of S1 - N on conbus: -4.87 [-6.53, -3.09] (n=100), predicted < 0
- Rule 5 (less caricature): FAIL. R² of trust on persona fields = 0.831 (needs < 0.6 and > shuffled 95th pct 0.366; v2: 0.887 on a 0-10 item)
- Rule 6 (personas add spread): not run in v3; v2: PASS. full SD 5.82, demographics SD 5.17, none SD 3.66
- Rule 7 (placebo): not run in v3; v2: PASS. Placebo line effect (diff in diff) = +0.57 [-0.67, +1.78] (n=100), noise 2.86
- Rule 8 (by subgroup): DIFFERS: conbus=1 tops S1 (n=17, indicative)
- Rule 9 (cross-model, reported only): HOLDS ACROSS MODELS. anthropic:claude-haiku-5-5: tau +1.00, top S4; gemini:gemini-3.5-flash-lite: tau +0.60, top S4; gemini:gemini-3.8-flash: tau +0.87, top S4; openai:gpt-6-luna: tau +0.69, top S4; openai:gpt-6.1-terra: tau +0.87, top S4; CLI vs API, same model: anthropic:claude-sonnet-5-5 - claude-cli:claude-sonnet-5-5 = +3.58 [+2.72, +4.43] (n=100), tau +0.73, top S4

## Runs

| run | planned cells | valid | failed after retry | cost |
|---|---|---|---|---|
| main | 1200 | 1200 | - | $7.08 |
| recall | 200 | 0 | - | $0.00 |
| demographics | 400 | 0 | - | $0.00 |
| placebo | 200 | 0 | - | $0.00 |
| none | 100 | 100 | - | $0.46 |
| cross-claude | 1200 | 0 | - | $0.00 |
| cross-anthropic | 1200 | 1200 | - | $3.52 |
| cross-api | 2400 | 2400 | - | $2.15 |
| cross-repeat-anthropic | 400 | 400 | - | $0.11 |
| cross-repeat-openai | 800 | 800 | - | $0.70 |
| cross-repeat-gemini | 800 | 800 | - | $0.73 |
| cross-recall-anthropic | 200 | 200 | - | $0.06 |
| cross-recall-openai | 400 | 400 | - | $0.35 |
| cross-recall-gemini | 400 | 400 | - | $0.37 |

## Main run (claude-cli:claude-sonnet-5-5): rules 1 and 3

Noise threshold: SD of call 1 - call 0 on action_index over S1, S2, S3, S4, / sqrt 2 = 3.02.

### action_index

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S4 | +61.62 [+60.54, +62.92] (n=100) | +3.75 [+2.71, +4.83] (n=100) |
| S1 | +59.46 [+58.96, +60.04] (n=100) | +1.58 [+1.00, +2.21] (n=100) |
| S2 | +58.33 [+58.21, +58.46] (n=100) | +0.46 [-0.00, +0.88] (n=100) |
| S3 | +58.12 [+57.62, +58.67] (n=100) | +0.25 [-0.17, +0.71] (n=100) |
| C0 | +57.88 [+57.37, +58.42] (n=100) | - |
| N | +55.04 [+53.92, +56.04] (n=100) | -2.83 [-3.79, -1.96] (n=100) |

### check

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S4 | +3.08 [+3.03, +3.12] (n=100) | +0.06 [+0.03, +0.10] (n=100) |
| S1 | +3.06 [+3.03, +3.10] (n=100) | +0.05 [+0.02, +0.09] (n=100) |
| S3 | +3.02 [+3.00, +3.04] (n=100) | +0.01 [-0.01, +0.03] (n=100) |
| C0 | +3.02 [+3.00, +3.04] (n=100) | - |
| S2 | +3.00 [+3.00, +3.02] (n=100) | -0.01 [-0.03, +0.00] (n=100) |
| N | +3.00 [+2.98, +3.00] (n=100) | -0.02 [-0.05, +0.00] (n=100) |

### contact

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S4 | +2.15 [+2.09, +2.21] (n=100) | +0.15 [+0.10, +0.21] (n=100) |
| S1 | +2.06 [+2.02, +2.10] (n=100) | +0.07 [+0.03, +0.11] (n=100) |
| S3 | +2.01 [+1.99, +2.04] (n=100) | +0.01 [-0.01, +0.04] (n=100) |
| S2 | +2.00 [+2.00, +2.00] (n=100) | +0.01 [-0.03, +0.03] (n=100) |
| C0 | +2.00 [+1.97, +2.02] (n=100) | - |
| N | +1.88 [+1.81, +1.93] (n=100) | -0.12 [-0.18, -0.07] (n=100) |

### action

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S4 | +2.17 [+2.12, +2.23] (n=100) | +0.23 [+0.17, +0.30] (n=100) |
| S1 | +2.01 [+2.00, +2.02] (n=100) | +0.07 [+0.04, +0.12] (n=100) |
| S2 | +2.00 [+1.99, +2.00] (n=100) | +0.06 [+0.03, +0.10] (n=100) |
| S3 | +1.95 [+1.91, +1.98] (n=100) | +0.01 [-0.03, +0.06] (n=100) |
| C0 | +1.94 [+1.90, +1.97] (n=100) | - |
| N | +1.74 [+1.66, +1.81] (n=100) | -0.20 [-0.27, -0.14] (n=100) |

### trust

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S1 | +1.14 [+1.06, +1.23] (n=100) | +0.12 [+0.06, +0.18] (n=100) |
| S4 | +1.12 [+1.01, +1.23] (n=100) | +0.10 [+0.04, +0.15] (n=100) |
| S3 | +1.08 [+0.98, +1.19] (n=100) | +0.06 [+0.01, +0.11] (n=100) |
| N | +1.04 [+0.93, +1.14] (n=100) | +0.01 [-0.03, +0.06] (n=100) |
| C0 | +1.02 [+0.93, +1.13] (n=100) | - |
| S2 | +0.97 [+0.85, +1.08] (n=100) | -0.06 [-0.10, -0.01] (n=100) |

### buy_again

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| N | +1.19 [+1.11, +1.28] (n=100) | +0.05 [+0.01, +0.10] (n=100) |
| S3 | +1.15 [+1.07, +1.22] (n=100) | +0.01 [-0.03, +0.04] (n=100) |
| S4 | +1.15 [+1.06, +1.23] (n=100) | +0.01 [-0.03, +0.04] (n=100) |
| C0 | +1.14 [+1.06, +1.22] (n=100) | - |
| S1 | +1.12 [+1.04, +1.20] (n=100) | -0.02 [-0.06, +0.02] (n=100) |
| S2 | +1.09 [+1.01, +1.19] (n=100) | -0.04 [-0.09, -0.01] (n=100) |

## Recall held constant: rule 2

Not run yet: recall.

## Persona effects: rule 4

Per-persona contrast (calls averaged) on the conbus code, least squares.

| item | contrast | slope per conbus step [95% CI] | status |
|---|---|---|---|
| action_index | S1 - N | -4.87 [-6.53, -3.09] (n=100) | gated |
| action_index | S4 - N | -2.57 [-4.58, -0.26] (n=100) | reported |
| action_index | S4 - S1 | +2.30 [+1.06, +3.67] (n=100) | reported |
| trust | S1 - N | +0.25 [+0.14, +0.37] (n=100) | reported |
| trust | S4 - N | +0.03 [-0.08, +0.14] (n=100) | reported |
| trust | S4 - S1 | -0.22 [-0.33, -0.13] (n=100) | reported |

## How much persona fields explain: rule 5

trust per persona and arm (calls averaged, centred on the arm mean) on the attitude and match fields as categories. Shuffled control: fields reassigned across personas, 1000 times. Ceiling: R² on persona id. Added: R² the attitudes add beyond the match fields.

| measure | value |
|---|---|
| r2 | 0.831 |
| shuffled_mean | 0.269 |
| shuffled_p95 | 0.366 |
| r2_minus_shuffled_mean | 0.562 |
| persona_id_ceiling | 0.888 |
| added_beyond_base | 0.636 |

## Spread by persona mode: rule 6

Not run yet: demographics.

## Placebo line: rule 7

Not run yet: placebo.

## Top arm by conbus: rule 8

| conbus level | personas | ranking on action_index | note |
|---|---|---|---|
| 1 | 17 | S1 60.0 > S4 58.8 > S2 58.1 > S3 56.9 > C0 55.1 > N 48.0 | indicative, exploratory (n < 30) |
| 2 | 62 | S4 61.8 > S1 59.2 > S2 58.3 > C0 58.3 > S3 58.1 > N 56.0 |  |
| 3 | 21 | S4 63.3 > S1 59.7 > S3 59.1 > C0 58.9 > S2 58.5 > N 57.9 | indicative, exploratory (n < 30) |

## Across model families: rule 9

Call-0 arm means against claude-cli:claude-sonnet-5-5. With 15 arm pairs tau moves in steps of 0.13 (one swapped pair: 0.87), so it describes agreement of order, not a test.

| model | Kendall tau | top arm | same top arm |
|---|---|---|---|
| anthropic:claude-haiku-5-5 | 1.000 | S4 | True |
| anthropic:claude-sonnet-5-5 | 0.733 | S4 | True |
| gemini:gemini-3.5-flash-lite | 0.600 | S4 | True |
| gemini:gemini-3.8-flash | 0.867 | S4 | True |
| openai:gpt-6-luna | 0.690 | S4 | True |
| openai:gpt-6.1-terra | 0.867 | S4 | True |

CLI vs API, same model (anthropic:claude-sonnet-5-5 minus claude-cli:claude-sonnet-5-5, per persona over the arms, call 0): +3.58 [+2.72, +4.43] (n=100); noise threshold 3.02.

## Per model: noise and recall test

Reported only; never changes the recommendation (PREREG-v3 amendment, 12 Dec 2026). Gap: top minus second of the model's call-0 arm means on action_index. Noise: the model's own SD of call 1 - call 0 over S1, S2, S3, S4, / sqrt 2. Recall: within noise if its absolute mean is below the model's noise.

| model | top two | gap, paired [95% CI] | noise | gap > noise | S4-recall - S1-recall [95% CI] | within noise |
|---|---|---|---|---|---|---|
| claude-cli:claude-sonnet-5-5 | S4 > S1 | +2.08 [+0.92, +3.33] (n=100) | 3.02 | no | -0.16 [-0.83, +0.50] (n=100), v2 | yes (v2, noise 2.86) |
| anthropic:claude-haiku-5-5 | S4 > S1 | +5.50 [+3.17, +7.83] (n=100) | 8.80 | no | +2.33 [-0.92, +5.50] (n=100) | yes |
| openai:gpt-6-luna | S4 > S1 | +1.08 [-0.92, +3.08] (n=100) | 6.15 | no | -1.92 [-3.75, -0.33] (n=100) | yes |
| openai:gpt-6.1-terra | S4 > S1 | +18.50 [+16.58, +20.33] (n=100) | 5.16 | yes | -0.00 [-0.92, +0.75] (n=100) | yes |
| gemini:gemini-3.8-flash | S4 > S1 | +4.17 [+2.25, +6.17] (n=100) | 7.17 | no | -1.67 [-2.83, -0.67] (n=100) | yes |
| gemini:gemini-3.5-flash-lite | S4 > S1 | +14.83 [+12.42, +17.33] (n=100) | 7.01 | yes | -0.08 [-3.00, +2.75] (n=100) | yes |

