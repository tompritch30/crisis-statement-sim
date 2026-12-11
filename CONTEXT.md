# Glossary

Use these words in code, tests and docs. Entries marked TBD are settled at the owner's design review (12 Dec 2026).

- **Persona**: one simulated audience member the model role-plays; identified by a persona id. Content and sampling: TBD after design review.
- **Statement**: one of the four CEO crisis statements about the air fryer fires, the thing being tested.
- **Arm**: one condition a persona is exposed to, usually one statement; scores are compared across arms.
- **Control arm**: the reference arm other arms are measured against (shift = arm minus control, per persona). What it contains (no statement, a neutral notice, other): TBD after design review.
- **Repeat**: one more independent model call for the same persona and arm (`repeat_index`), used to measure how stable answers are.
- **Check**: a confidence check on the result: bootstrap rank-first share, gap CI, shift vs control, spread, repeat agreement.
- **Backend**: an implementation of `Backend.complete(CompletionRequest) -> Completion`: the Claude CLI, the Anthropic API, the cache wrapper, or the test fake.
- **Outcome**: the score each persona gives per arm and repeat. Which questions and scale: TBD after design review.
