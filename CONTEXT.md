# Glossary

Use these words in code, tests and docs.

- **Persona**: one simulated audience member the model role-plays, identified by `persona_id` (0-99, the order households were drawn). It is a RECS 2024 household that uses an air fryer weekly (successive weighted draws without replacement, approximately proportional to `NWEIGHT` at n/N = 100/7,134 = 1.4%), plus an assigned trust in big business (high/low, half each within every age band), rendered as a short first-person text from survey facts only. Source row: `DOEID`.
- **Respondent age**: the age of the RECS respondent (`HHAGE_PUB`), the person the persona speaks as. The age subgroup (65+ vs under 65) uses it; PREREG calls it "householder", but it is not necessarily the oldest person in the home.
- **Statement**: one of the four CEO crisis statements about the air fryer fires, the thing being tested.
- **Arm**: one condition a persona is exposed to: an id, the statement text, and whether the incident facts say a recall has been announced. Arms are data (`stimulus.ARMS`, `stimulus.RECALL_ARMS`); a new run adds arms. Arm ids never reach the model.
- **Control arm**: `C0`, the holding statement ("We're aware of the reports and are looking into them."). Shift = arm minus `C0`, per persona. `N` (deny/minimise) is a sanity arm that should come last, not a control.
- **Call index**: which independent call this is for one persona and arm (0 = main run, 1 = retest). Part of the cache key, never sent to the model. `stats.py` calls this axis "repeat".
- **Attempt**: a retry of the same call after a rejected reply (0 = first try, 1 = the one retry). Also in the cache key.
- **Cell**: one persona x arm x call index; the unit the runner runs, keyed `<arm id>/<persona id>/<call index>`.
- **Outcome**: what a persona answers per cell (`responses.Answer`): the 24-hour action (five options; **stopped** = one of the three stop options, the primary outcome), likelihood to check the unit or contact the company (0-100), trust in the company now (0-10), would buy the brand again (0-10), a gut reaction and what they still want to know or get (free text).
- **Need**: what an owner still wants to know or get, coded from the `still_want` free text by the fixed keyword codebook in `needs.py` (check my unit, refund or replacement, timeline, cause, other products, other). Exploratory.
- **Failure**: a reply that gives no outcome: `empty`; `refused` (the backend reported stop reason "refusal"); `no_json` (prose only, e.g. a persona declining or a schema run that ended without structured output); `truncated` (stop reason "max_tokens" or a cut-off object); `invalid`; or `wrong_model` (served model is not the pinned id or its dated snapshot). Recorded, retried once, never dropped; re-judged from the raw reply whenever results are loaded.
- **Prompt hash**: SHA256 of everything one call shows the model (shared instructions, person, user prompt, schema), stored on every record so a resumed run refuses to mix prompts.
- **Check**: a confidence check on the result: bootstrap rank-first share, gap CI, shift vs control, spread, repeat agreement.
- **Backend**: an implementation of `Backend.complete(CompletionRequest) -> Completion`: the Claude CLI, the Anthropic API, the cache wrapper, or the test fake.
