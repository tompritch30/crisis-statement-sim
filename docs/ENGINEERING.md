# Engineering rules

The owner's standard for this repo. Lint, mypy and pre-commit enforce what they can; the rest is checked in review (`code-review` skill reads this file).

## Code

- Comments explain why, never what. No commented-out code (ruff `ERA`).
- Data that crosses a boundary (model requests and replies, files on disk, config) is a frozen Pydantic model with `extra="forbid"`. Inside the package, plain typed functions and frozen dataclasses.
- Deep modules with small interfaces. A module earns its place when deleting it would push complexity onto its callers.
- SOLID only where it earns its keep. No abstraction without a second caller. The one planned exception is the LLM `Backend` seam: real backends and the test fake vary across it from day one.
- Full type hints; `mypy --strict` passes.
- No `from __future__ import annotations` (banned by ruff `TID251`): unneeded on 3.12 and it defers annotation errors in Pydantic models.
- No catch-all `except:` or `except Exception:` (ruff `E722`, `BLE001`). Catch the error you can handle; let the rest crash with a traceback.
- No `print` left in library code (ruff `T20`). Scripts and hooks may print to stderr.
- Randomness is a seeded `np.random.Generator` passed in by the caller. Never the global RNG.
- Secrets come from the environment (`ANTHROPIC_API_KEY`) and are never printed, logged, cached or committed.

## Tests

- Test behaviour through public interfaces. A test that breaks on a refactor with no behaviour change is a bad test.
- No mocking our own code (`unittest.mock` is banned by ruff). The only replaced boundary is the LLM backend: `tests/fakes.py:FakeBackend`, or a fake `claude` executable / local HTTP stub that stands in for the real service.
- No tests that assert exact prompt wording, log formats or other strings that will be tuned.
- Expected values are hand-computed or come from an independent source, never recomputed the way the code does.
- Each test must be able to fail for a real bug. If you cannot name the bug it catches, delete it.
- Deterministic: fixed seeds, no wall-clock or network dependence in the default run.

## Process

- TDD: failing test first, then the code; commit test and code together.
- One change = one branch = one PR = one squash commit on main. History should read as the story of the study, one line per step.
- Commit subject: Conventional Commit, at most 50 characters, no body (the hook enforces it). The why goes in the PR description and `docs/DECISIONS.md`, not the commit.
- Every commit passes `uv run lefthook run pre-commit`. Never `--no-verify`, never force-push, never push to main.
- Every PR gets a review from an agent that did not write it (`code-review` skill) before the lead merges.
- Prior art first: reuse a reputable library before writing one; record adopt/reject in one line in `docs/AGENT-LOG.md`.
- Deterministic code before any model call.
