# Pre-registration

Written and committed before the main run. The commit time is the record. Anything decided later is marked as such in [DECISIONS.md](DECISIONS.md).

## Question
Which of the four statements should the CEO lead with, judged by whether US air fryer owners act? And if a recall is happening anyway, which framing should go with it?

## Prediction written before the run (the PR textbook)
Crisis-communication research predicts, for consumers: S4 (recall) > S1 (accountability) > S3 (independent review) > S2 (transparency). Reasons: corrective action is the base response for an accidental product-harm crisis; an apology helps for a competence failure; an independent review helps if it is seen as independent; "what we knew and when" invites "so you knew?". The results open with where the simulation agreed with this and where it didn't.

Pilot expectation (gate 2): S1-S3 land between the holding statement and S4 on the primary outcome, in roughly the textbook order.

## Design (fixed)
- Personas: 100 US households that use an air fryer, from the 2024 Residential Energy Consumption Survey, seed 71904 (`data/personas.jsonl`). Trust in big business assigned 50/50.
- Model: Sonnet 5.5 (`claude-sonnet-5-5`), effort low, through the Claude CLI; replies from any other model are rejected.
- Prompt: the persona as the system prompt; a fixed incident frame; one statement per call; free text first, then the structured answers (decision 11).
- Arms: S1-S4 (verbatim), C0 holding statement, N deny/minimise.

## What the pilot already showed (so it isn't mistaken for a main-run finding)
- The holding statement already gets 90-100% "stop using it"; hence the 0-100 primary (decision 9).
- Personas vs a persona-free prompt (rule written before it ran, decision 12): personas raise the 0-100 level by 4-7 points, but the spread across personas (SD about 4) is about the same as call-to-call noise without a persona. Expectation for the main run: personas shift the level, not the ranking.
- Pilot replies are not reused: the run name is part of every cache key, so all main-run calls are fresh.

## Outcomes
- **Primary:** "How likely are you to check whether your unit is affected, or to contact the company?" (0-100). Chosen by the pre-written pilot rule (decision 9).
- Secondary: share choosing one of the three "stop" options; trust (0-10); would buy again (0-10).
- Free text: coded afterwards into what owners still want (method in section "After the run").

## Runs
| Run | Arms | Personas x calls |
|---|---|---|
| main | S1-S4, C0, N | 100 x 1 |
| retest | S1-S4, C0, N | 30 x 1 more (call-to-call noise) |
| recall-constant | S1-S4 with "the company has announced a recall of affected units" in the facts | 100 x 1 |
| no-persona | S1-S4, C0 with a persona-free prompt | 25 calls each |
| rewording | the top two statements from `main`, each reworded once keeping the meaning (written after `main`, before running) | 100 x 1 |

## Analysis and rules
1. **Effects vs the holding statement:** per persona, statement minus C0 on the primary; mean and 95% bootstrap interval (2,000 resamples of personas).
2. **Ranking and rank stability:** rank S1-S4 by the primary mean; share of persona resamples in which each comes first (ties split). Words: >= 80% "stable", 60-80% "leaning", < 60% "too close to call".
3. **Noise rule:** take the 120 pairs from `retest` personas 0-29 on S1-S4 (each persona's call 1 minus its call 0 from `main`, same arm), pooled, and compute their sample SD (ddof=1) on the primary. The winner's mean lead over the runner-up must be larger than that SD divided by sqrt(2), i.e. the noise in one call's score. If it isn't, the call is "too close to call", whatever the rank stability says.
4. **Recall held constant:** same ranking and stability on `recall-constant`. This is the framing answer. If the order of S1-S3 changes against `main`, the email says so.
5. **Rewording:** the winner holds if, under rewording, the top two keep their order, or their gap stays within the noise band from rule 3.
6. **Do the personas matter?** Compare `no-persona` with `main` on S1-S4 and C0: means, SDs and ranking. Reported in three parts: whether the ranking of S1-S4 is the same; whether the means differ by more than 3 points; whether the SDs differ by more than 2 points. If the ranking is the same, we say the personas did not change the recommendation (even if they shift the level). No-persona option order is split 13/12 per arm (alternating by call index).
7. **Sanity:** N is lowest of the six on the primary in `main`. If not, stop and investigate before reporting anything.
8. **Decision rule:** the primary outcome picks the recommendation. If the recommended statement trails the runner-up on trust by more than 1 point (0-10), the recommendation stands and the trade-off is named.

## Subgroups (hints only)
Children at home vs not; householder 65+ vs under 65; high vs low trust. Expected: children at home and low trust raise action; 65+ is the group the literature says models simulate worst. Groups under 30 personas are marked indicative.

## After the run (exploratory, labelled as such)
- Code the "still want" free text into a small fixed set of needs (how to check my unit, refund or replacement, timeline, cause, safety of other products, other). One model pass with a fixed codebook; a second pass on a 30-reply sample checks agreement.
- If one need clearly dominates, write a fifth statement that answers it on top of the best statement, and test it (100 personas x 2 calls) against that best statement.

## What would change the recommendation
The winner failing the noise rule, losing its lead under rewording, or the framing answer reversing once the recall is held constant.

## Known limits, stated in advance
Stated intentions, not behaviour (real recall response is far lower than any simulated "stop" share). One model family. The survey fields are about energy use, not risk attitudes. The CLI adds its own boilerplate context to every call (identical across arms).
