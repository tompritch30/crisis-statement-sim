# Results (v2)

Every number below comes from a language model answering as survey personas, not from people. Rules: docs/PREREG-v2.md.

- Rule 1 (recommendation): S4 RECOMMENDED. S4 - S1 = +3.71 [+2.97, +4.50] (n=100), noise threshold 2.86
- Rule 2 (recall held constant): WITHIN NOISE: the recall, not the wording, drives the lead. S4-recall - S1-recall = -0.16 [-0.83, +0.50] (n=100), noise 2.86
- Rule 3 (denial lowest): PASS. Lowest on check_or_contact: N (expected N)
- Rule 4 (persona effects kept): PASS. Slope of S1 - N on conbus: -4.78 [-6.28, -3.18] (n=100), predicted < 0
- Rule 5 (less caricature): FAIL. R² of trust on persona fields = 0.887 (needs < 0.6 and > shuffled 95th pct 0.377; v1: 0.90-0.97)
- Rule 6 (personas add spread): PASS. full SD 5.82, demographics SD 5.17, none SD 3.66
- Rule 7 (placebo): PASS. Placebo line effect (diff in diff) = +0.57 [-0.67, +1.78] (n=100), noise 2.86
- Rule 8 (by subgroup): SAME IN EVERY GROUP
- Rule 9 (cross-model, reported only): not run yet

## Runs

| run | planned cells | valid | failed after retry | cost |
|---|---|---|---|---|
| pilot-full | 60 | 60 | - | $0.42 |
| pilot-demographics | 60 | 60 | - | $0.40 |
| main | 1200 | 1200 | - | $6.31 |
| recall | 200 | 200 | - | $1.33 |
| demographics | 400 | 400 | - | $2.47 |
| placebo | 200 | 200 | - | $1.10 |
| none | 100 | 100 | - | $0.41 |
| cross-model | 1200 | 0 | - | $0.00 |

## Main run (claude-cli:claude-sonnet-5-5): rules 1 and 3

Noise threshold: SD of call 1 - call 0 on check_or_contact over S1, S2, S3, S4, / sqrt 2 = 2.86.

### check_or_contact

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S4 | +77.75 [+76.83, +78.61] (n=100) | +11.44 [+10.68, +12.26] (n=100) |
| S1 | +74.04 [+73.11, +74.94] (n=100) | +7.72 [+6.98, +8.43] (n=100) |
| S2 | +71.01 [+69.96, +72.06] (n=100) | +4.69 [+3.92, +5.46] (n=100) |
| S3 | +68.19 [+67.07, +69.35] (n=100) | +1.86 [+1.05, +2.73] (n=100) |
| C0 | +66.32 [+65.12, +67.43] (n=100) | - |
| N | +61.86 [+60.61, +63.14] (n=100) | -4.46 [-5.62, -3.33] (n=100) |

### trust

| arm | mean [95% CI] | minus C0, paired |
|---|---|---|
| S4 | +3.62 [+3.38, +3.85] (n=100) | +0.62 [+0.53, +0.73] (n=100) |
| S1 | +3.29 [+3.10, +3.50] (n=100) | +0.30 [+0.23, +0.38] (n=100) |
| S3 | +3.19 [+3.01, +3.38] (n=100) | +0.19 [+0.12, +0.26] (n=100) |
| N | +3.10 [+2.88, +3.35] (n=100) | +0.11 [+0.02, +0.20] (n=100) |
| C0 | +3.00 [+2.82, +3.17] (n=100) | - |
| S2 | +2.98 [+2.82, +3.17] (n=100) | -0.01 [-0.07, +0.06] (n=100) |

## Recall held constant: rule 2

| arm | check_or_contact mean [95% CI] |
|---|---|
| S1-recall | +79.99 [+79.03, +80.94] (n=100) |
| S4-recall | +79.83 [+78.93, +80.75] (n=100) |
| S4-recall - S1-recall, paired | -0.16 [-0.83, +0.50] (n=100) |

## Persona effects: rule 4

Per-persona contrast (calls averaged) on the conbus code, least squares.

| item | contrast | slope per conbus step [95% CI] | status |
|---|---|---|---|
| check_or_contact | S1 - N | -4.78 [-6.28, -3.18] (n=100) | gated |
| check_or_contact | S4 - N | -4.49 [-6.05, -2.88] (n=100) | reported |
| check_or_contact | S4 - S1 | +0.28 [-0.86, +1.44] (n=100) | reported |
| trust | S1 - N | +0.18 [+0.01, +0.34] (n=100) | reported |
| trust | S4 - N | -0.13 [-0.27, -0.01] (n=100) | reported |
| trust | S4 - S1 | -0.31 [-0.43, -0.20] (n=100) | reported |

## How much persona fields explain: rule 5

trust per persona and arm (calls averaged, centred on the arm mean) on the attitude and match fields as categories. Shuffled control: fields reassigned across personas, 1000 times. Ceiling: R² on persona id. Added: R² the attitudes add beyond the match fields.

| measure | value |
|---|---|
| r2 | 0.887 |
| shuffled_mean | 0.280 |
| shuffled_p95 | 0.377 |
| r2_minus_shuffled_mean | 0.607 |
| persona_id_ceiling | 0.927 |
| added_beyond_base | 0.665 |

## Spread by persona mode: rule 6

SD across personas of call-0 check_or_contact, mean over C0, N, S1, S4.

| mode | SD |
|---|---|
| none | 3.655 |
| demographics | 5.169 |
| full | 5.818 |

## Placebo line: rule 7

| item | effect of the line, diff in diff [95% CI] |
|---|---|
| check_or_contact | +0.57 [-0.67, +1.78] (n=100) |

## Top arm by conbus: rule 8

| conbus level | personas | ranking on check_or_contact | note |
|---|---|---|---|
| 1 | 17 | S4 78.8 > S1 75.5 > S2 71.3 > S3 67.2 > C0 67.0 > N 55.9 | indicative, exploratory (n < 30) |
| 2 | 62 | S4 78.0 > S1 74.2 > S2 71.3 > S3 69.2 > C0 67.3 > N 63.2 |  |
| 3 | 21 | S4 76.2 > S1 72.3 > S2 69.9 > S3 65.9 > C0 63.0 > N 62.7 | indicative, exploratory (n < 30) |

## Across model families: rule 9

Not run yet: cross-model.

