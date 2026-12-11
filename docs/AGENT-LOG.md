# Agent log

Newest at the bottom. One dated entry per working session: who, what, decisions, evidence, open items.

## 2026-12-11: design-independent scaffold

**Who**: Claude Code subagent, Opus 5.5 (medium effort), briefed by the owner's lead session.

**Built**
- uv package `statement_sim` (Python 3.12, src layout); deps pydantic, anthropic, numpy; dev pytest, ruff, mypy (strict), lefthook (PyPI wheel, 2.3.2).
- `lefthook.yml` (pre-commit: ruff check, ruff format --check, mypy, pytest; commit-msg: `scripts/check_commit_msg.py`), `.github/workflows/ci.yml` (not pushed).
- `src/statement_sim/llm.py`: `Backend` Protocol, `ClaudeCliBackend`, `AnthropicApiBackend`, `CachedBackend`; usage log `data/usage.jsonl`.
- `src/statement_sim/stats.py`: `rank_first` (clustered bootstrap), `shift_vs_control`, `answer_spread`, `repeat_agreement`.
- `scripts/smoke_cli.py`: one tiny real call through `CachedBackend(ClaudeCliBackend())`.
- Docs: `CLAUDE.md`, `CONTEXT.md` (glossary, TBDs marked), `docs/ENGINEERING.md`, `README.md`.

**Decisions**
- Prior art: lefthook from PyPI (adopt; no Node needed). Ruff `TID251` bans `from __future__ import annotations` and `unittest.mock`; `BLE`/`E722`/`ERA`/`T20` enforce the other owner rules (adopt; lint beats review). Bootstrap written in numpy rather than `scipy.stats.bootstrap` (reject: scipy has no clustered resampling and would add a heavy dependency for ~20 lines).
- Known difference, sampling: API version 2026-10-21 returns 400 for `temperature`/`top_p`/`top_k` on every model, and anthropic SDK 2.20 has no `temperature` argument; the CLI has no flag either. `CompletionRequest.temperature` is optional (default None) and both backends raise `UnsupportedSamplingError` if it is set. Repeats vary at each model's default sampling.
- Known difference, CLI: `claude -p` has no max_tokens flag; `ClaudeCliBackend` does not apply `max_tokens` (it still keys the cache). Effort/thinking run at CLI defaults. `--safe-mode` keeps the owner's CLAUDE.md, skills, hooks and MCP out of persona calls; `--tools ""` gives no tools.
- CLI `input_tokens` = fresh + cache-write + cache-read prompt tokens. API backend leaves `cost_usd` None (no price table to go stale).
- Stats: personas are the resampling unit; `answer_spread` is the SD across personas of persona-mean answers (audience split), not the SD of all raw answers.
- Tests replace only the model boundary: a fake `claude` executable (`tests/fake_claude.py`), a local HTTP stand-in for the Messages API, and `tests/fakes.py:FakeBackend`.
- Deferred to the owner's design review on 12 Dec 2026: audience, persona content and sampling, prompts, outcome questions and scale, control arm, number of repeats, model and effort choice.

**Evidence**: `uv run lefthook run pre-commit` green (70 tests). Smoke test NOT run successfully: `claude auth status` in WSL reports `Login: Expired` for the CLI login account; `scripts/smoke_cli.py` failed with `claude CLI exited 1: Failed to authenticate: OAuth session expired and could not be refreshed`. No usage line was written (the backend logs only successful calls).

**For the owner**
- Log the WSL Claude CLI back in (`claude auth login` inside WSL), then `uv run python scripts/smoke_cli.py` and check `data/usage.jsonl`.
- The `_CliResult` parser follows the documented `claude -p --output-format json` shape (`result`, `is_error`, `usage`, `total_cost_usd`, `modelUsage`) but has not yet been checked against a live reply.
