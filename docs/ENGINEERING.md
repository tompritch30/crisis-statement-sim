# Engineering rules

The rules I hold this repo to. Lint, mypy and pre-commit enforce what they can; the rest is checked in review against this file.

## Code

- Comments explain why, never what. No commented-out code (ruff `ERA`).
- Data that crosses a boundary (model requests and replies, files on disk, config) is a frozen Pydantic model with `extra="forbid"`. Inside the package, plain typed functions and frozen dataclasses.
- Deep modules with small interfaces. A module earns its place when deleting it would push complexity onto its callers.
- SOLID only where it earns its keep. No abstraction without a second caller. The one exception is the model `Provider` seam. The Claude Code CLI adapter, the Anthropic, OpenAI and Gemini API adapters and the test fake vary across it.
- Full type hints; `mypy --strict` passes.
- No `from __future__ import annotations` (banned by ruff `TID251`): unneeded on 3.12 and it defers annotation errors in Pydantic models.
- No catch-all `except:` or `except Exception:` (ruff `E722`, `BLE001`). Catch the error you can handle; let the rest crash with a traceback.
- No `print` left in library code (ruff `T20`). Scripts and hooks may print to stderr.
- Randomness is a seeded `np.random.Generator` passed in by the caller. Never the global RNG.
- No secrets in the repo. The study model runs through the logged-in Claude Code CLI, and the API adapters read their keys only from environment variables, which the CLI never sees. Nothing personal reaches `results/` (`make results` refuses to write if it finds an email address or a local path).

## Tests

- Test behaviour through public interfaces. A test that breaks on a refactor with no behaviour change is a bad test.
- No mocking our own code (`unittest.mock` is banned by ruff). The only replaced boundary is the model: `tests/fakes.py` holds a fake provider and fake SDK clients, and the CLI adapter takes a fake `subprocess.run`.
- No tests that assert log formats or other strings that will be tuned. The prompt is the one exception. It is frozen for the study, so a test pins its hash and any change to the wording fails before a run.
- Expected values are hand-computed or come from an independent source, never recomputed the way the code does.
- Each test must be able to fail for a real bug. If you cannot name the bug it catches, delete it.
- Deterministic: fixed seeds, no wall-clock or network dependence in the default run.

## Process

- TDD: failing test first, then the code; commit test and code together.
- One study step = one commit on main. History should read as the story of the study, one line per step.
- Commit subject: Conventional Commit, at most 50 characters, no body (a commit-msg hook enforced it during the build; it is at tag `v1`). The why goes in `docs/DECISIONS.md`, not the commit.
- Every commit passes `uv run lefthook run pre-commit`. Never `--no-verify`, never force-push.
- Agents don't push. I commit each reviewed step to main and push it; CI reruns the same checks on every push.
- Every step gets a review from an agent that did not write it before it is committed.
- Prior art first: reuse a reputable library before writing one; record adopt/reject in one line in `docs/AGENT-LOG.md`.
- Deterministic code before any model call.
