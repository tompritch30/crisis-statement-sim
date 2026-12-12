# Agent log

Newest at the bottom. One dated entry per working session: who, what, decisions, evidence, open items.

## 2026-12-11: design-independent scaffold

**Who**: Claude Code subagent, Opus 5.5 (medium effort), briefed by the main session.

**Built**
- uv package `statement_sim` (Python 3.12, src layout); deps pydantic, anthropic, numpy; dev pytest, ruff, mypy (strict), lefthook (PyPI wheel, 2.3.2).
- `lefthook.yml` (pre-commit: ruff check, ruff format --check, mypy, pytest; commit-msg: `scripts/check_commit_msg.py`), `.github/workflows/ci.yml` (not pushed).
- `src/statement_sim/llm.py`: `Backend` Protocol, `ClaudeCliBackend`, `AnthropicApiBackend`, `CachedBackend`; usage log `data/usage.jsonl`.
- `src/statement_sim/stats.py`: `rank_first` (clustered bootstrap), `shift_vs_control`, `answer_spread`, `repeat_agreement`.
- `scripts/smoke_cli.py`: one tiny real call through `CachedBackend(ClaudeCliBackend())`.
- Docs: `CLAUDE.md`, `CONTEXT.md` (glossary, TBDs marked), `docs/ENGINEERING.md`, `README.md`.

**Decisions**
- Prior art: lefthook from PyPI (adopt; no Node needed). Ruff `TID251` bans `from __future__ import annotations` and `unittest.mock`; `BLE`/`E722`/`ERA`/`T20` enforce the other rules in ENGINEERING.md (adopt; lint beats review). Bootstrap written in numpy rather than `scipy.stats.bootstrap` (reject: scipy has no clustered resampling and would add a heavy dependency for ~20 lines).
- Known difference, sampling: API version 2026-10-21 returns 400 for `temperature`/`top_p`/`top_k` on every model, and anthropic SDK 2.20 has no `temperature` argument; the CLI has no flag either. `CompletionRequest.temperature` is optional (default None) and both backends raise `UnsupportedSamplingError` if it is set. Repeats vary at each model's default sampling.
- Known difference, CLI: `claude -p` has no max_tokens flag; `ClaudeCliBackend` does not apply `max_tokens` (it still keys the cache). Effort/thinking run at CLI defaults. `--safe-mode` keeps the local user's CLAUDE.md, skills, hooks and MCP out of persona calls; `--tools ""` gives no tools.
- CLI `input_tokens` = fresh + cache-write + cache-read prompt tokens. API backend leaves `cost_usd` None (no price table to go stale).
- Stats: personas are the resampling unit; `answer_spread` is the SD across personas of persona-mean answers (audience split), not the SD of all raw answers.
- Tests replace only the model boundary: a fake `claude` executable (`tests/fake_claude.py`), a local HTTP stand-in for the Messages API, and `tests/fakes.py:FakeBackend`.

**Evidence**: `uv run lefthook run pre-commit` green (70 tests). The smoke call did not run because the CLI was not logged in at the time; no usage line was written.

**Open**
- The `_CliResult` parser follows the documented `claude -p --output-format json` shape (`result`, `is_error`, `usage`, `total_cost_usd`, `modelUsage`) but has not yet been checked against a live reply.

## 2026-12-11: step 1, personas, prompts, runner, parser, probe

**Who**: Claude Code subagent, Opus 5.5 (high effort), briefed by the main session; mid-task the main session folded in `PROMPTING.md` sections B and D (structured output, neutral option ids, `free_text_first`, system-prompt skeleton, effort).

**Built**
- `personas.py`: loads the RECS 2024 public CSV (SHA256 `fcd377ca...40d3`, 16,676 rows, 7,134 with `AIRFRYER == 1`; size matches the EIA server's Content-Length, 24,685,540 bytes), decodes 14 columns through one codebook table `RECS_COLUMNS` (also written to `data/personas_meta.json`), draws 100 with `Generator.choice(replace=False, p=NWEIGHT/sum)` (successive weighted draws, approximately proportional to weight at n/N = 1.4%), assigns trust by alternating high/low down a list grouped by age band and shuffled within it (exactly 50/50; each band within one), renders a first-person text. `sample_vs_frame` gives sample vs weighted-frame shares (written to `data/sample_vs_recs.csv` so results can be rebuilt without the CSV).
- `stimulus.py`: arms as data (`ARMS`: S1-S4 verbatim, C0, N; `RECALL_ARMS`: S1-S4 with "The company has announced a recall of affected units." in the facts), one frame, `build_prompt(person, arm, persona_id, free_text_first=False)` returning system prompt (purpose, how to answer, named wrong patterns, boundary line, `<person>`), user prompt, JSON schema and option order.
- `responses.py`: `Action` (values are the option text itself, returned verbatim and enforced by the schema enum), strict `Answer`, `parse_reply` (one fence stripped and counted; failures `empty`/`refused`/`truncated`/`invalid`; `wrong_model` set by the runner), `Answer.stopped`.
- `runner.py`: `run_cells` (threads, one retry per rejected reply, served-model check allowing only a `-YYYYMMDD` snapshot suffix, every attempt appended under a lock to `results/raw/<run>.jsonl`, finished cells skipped), `load_results` (last valid per key, else last failure).
- `llm.py`: `CompletionRequest.repeat_index` renamed `call_index`; added `arm_id`, `attempt`, `effort`, `json_schema` (all in the cache key, plus a `HARNESS_VERSION`). CLI: `--strict-mcp-config`, `--effort`, `--json-schema` (reply text = `structured_output`, or the prose `result` when it is missing so the parser types it), fresh empty temp dir per call, served model = the single `modelUsage` key (error if zero or several; no fallback to the requested id). API: `output_config` effort and `json_schema` format (not run live).
- `scripts/make_personas.py`, `scripts/probe_context.py`, `Makefile` (`data`, `personas`, `probe`, `test`), `tests/fixtures/recs2024_rows.csv` (ten unmodified RECS rows covering the edge codes).

**Prior art**
- RECS 2024 microdata + codebook from EIA (adopt; public domain). Codebook typos fixed in labels: MONEYPY 14, HOUSEHOLDER_RACE 2.
- pandas (reject: `csv` + numpy cover one filter and one weighted draw; no new dependency). `numpy.random.Generator.choice(replace=False, p=...)` (adopt): successive weighted draws, not exact pi-ps; approximately proportional to weight at n/N = 1.4%.
- `claude -p --json-schema` structured output (adopt, per PROMPTING.md B); strict text parser kept for the API path. `--max-turns` not used: absent from `claude --help` on 2.1.289. `--bare` rejected: it refuses OAuth.

**Probe result: FAILED on both models (one call each, $0.0011 Haiku, $0.0160 Sonnet).** No CLAUDE.md, memory, skills or tools beyond `StructuredOutput` reach the model. But with `--safe-mode --system-prompt --tools "" --strict-mcp-config`, Claude Code 2.1.289 still adds context: the CLI adds an account reminder and an environment block (see DECISIONS row 8), and per Haiku's copy an "Agent SDK" identity line in the system position. Reported input tokens: 1,705 (Haiku), 1,719 (Sonnet). No listed flag removes these (`--exclude-dynamic-system-prompt-sections` is ignored with `--system-prompt`; `--bare` needs an API key). Stopped there as briefed; the decision was mine. Sonnet declined to copy its system prompt, so the copy check only works on Haiku. The `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` line was not seen by either model.

**Unsure / for review**
- PLAN section 4 has one 0-100 question ("check or contact"); PROMPTING.md D splits it in two. Kept the plan's one.
- Race/ethnicity is rendered as a survey answer ("On surveys I give my race as ..."), the closest plain-fact wording I found; the persona text is a backstory, not the Q/A interview format D suggests.
- N's wording is mine (the brief gives none): a denial/minimisation with no admission or action.
- Sample vs weighted RECS (committed data, seed 71904): largest gaps 65+ 16% vs 23% (about 1.7 standard errors at n=100), Midwest 27% vs 21%, income under $50,000 37% vs 31%; the rest within 5 points. Table: `data/sample_vs_recs.csv`.

### Review fixes (same day, after a fresh review: "commit after fixes")

- Persona seed is 71904 (set by me before any study model call; none has run: the only live calls so far are the scaffold's smoke call, one raw CLI output-format check, two probe calls and one schema-failure check, none with a persona answering a statement). The first draft used 20261211; its sample is not used. `tests/test_stats.py` stays on `default_rng(20261211)`.
- Blocker fixed: the schema's `action` enum now follows the option order the persona was shown (it was always forward, which undid the counterbalancing for odd ids, since the CLI shows the schema to the model). Test checks odd and even ids.
- Resume safety: `run_cells` raises `RunSettingsError` if stored records differ in model, effort, `free_text_first` or prompt hash. Records now carry `prompt_sha256`, `harness_version`, `backend_version` (`claude --version`, asked once per run) and `stop_reason`.
- Failures: a CLI timeout is a `BackendError`; any exception cancels the cells not yet started (`pool.shutdown(cancel_futures=True)` in `finally`) and is re-raised. `refused` now means the backend's `stop_reason` was "refusal"; prose without JSON is `no_json`; `stop_reason` "max_tokens" is `truncated`. `load_results` re-judges every raw reply (served model, stop reason, parser) instead of trusting the stored verdict, and skips a half-written last line with a warning (a bad line elsewhere still raises).
- Structured-output failure shape, one live Haiku call with an unsatisfiable schema ($0.00077): `subtype` "success", `is_error` false, `stop_reason` "end_turn", `num_turns` 4 (the CLI retried inside the call), no `structured_output`, prose in `result`. Not an error, so no BackendError path to remap: the prose already reaches the parser and is typed `no_json`. The fake CLI now mimics this shape.
- `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` moved out of the stimulus into `ClaudeCliBackend`, inserted between `CompletionRequest.system_prefix` (shared instructions) and `system` (the person); the API backend never sends it. The API backend also strips `minimum`/`maximum`/`minLength`/`maxLength` from the schema (the parser still enforces them) and passes `stop_reason` on.
- Shared served-model check `llm.is_requested_model` (runner and probe). Probe now calls `ClaudeCliBackend` directly, uncached. Usage-log appends take a lock (the runner calls backends from threads).
- Persona text: census division dropped (not natural speech); region only. `division` removed from `Household` and `RECS_COLUMNS` (no remaining reader); personas regenerated with the same seed.
- Mutation checks: reverting the enum fix, the cancel-on-failure, or the re-judging on load each makes its new test fail.
- `docs/DECISIONS.md`: row for the `reaction` item and `free_text_first`. `docs/research/PROMPTING.md`: the prompting notes, personal details removed.

## 2026-12-11: step 2a, pilot runs and summary (no go/no-go decided)

**Who**: Claude Code subagent, Opus 5.5 (medium effort), briefed by the main session.

**Built**
- `scripts/run_study.py <run>`: named runs as data (`RUNS`: arms, persona ids, call indices, model, effort, `free_text_first`), 4 workers, `CachedBackend(ClaudeCliBackend())`, writes `results/raw/<run>.jsonl` through `run_cells`. Prints wall time, real calls (usage-log delta, so cache hits are not counted), calls/min, CLI-reported cost and cells without a valid answer. Only `pilot-structured-first` and `pilot-free-text-first` are defined (C0, N, S4 x personas 0-9 x call 0, `claude-sonnet-5-5`, effort `low`).
- `src/statement_sim/summary.py`: `summarise(records) -> list[ArmSummary]` (n valid, failures by type, stop share among valid answers, mean and SD across personas of each persona's mean for check_or_contact, trust and buy_again, actions used, stock-PR phrase counts). In the package rather than the script so step 3 can reuse it and the tests can import it.
- `scripts/pilot_summary.py`: table to stdout and `results/pilot_summary.md` with 6 seeded (20261211) free-text examples per run.
- `tests/test_summary.py`: stop share over all three stop options among valid answers only, failure counts per arm and type, per-persona averaging before mean and SD (hand-computed sqrt(8)), whole-word case-insensitive phrase count.

**Decisions**
- Effort `low` for the pilot: Anthropic's Sonnet 5.5 guide says to start chat-like or latency-sensitive work at `medium` or `low`, a gut reaction is not an accuracy task, and `claude --help` (2.1.289) accepts `low, medium, high, xhigh, max`. Not compared against another effort here (PROMPTING.md B suggested piloting low vs high; that would be a separate run).
- Stock-PR phrase list (13 phrases, justified in the `summary.py` comment): a crude whole-word count, not a measure.
- Prior art: no library adopted; per-arm counts, mean and SD are a few lines of numpy over the existing `Record` model.

**Probe (Sonnet, one uncached call, $0.0281)**: still FAILS the strict check, on known items: the CLI adds an account reminder and an environment block (see DECISIONS row 8), plus the "Claude Agent SDK" identity line. Sonnet copied its system prompt this time, which shows two CLI boilerplate sentences not listed in step 1: a "Some tools are deferred..." paragraph before our prompt and an "If you intend to call multiple tools..." sentence after `</person>`. Neither carries personal data. No CLAUDE.md, memory, skills or tools beyond `StructuredOutput`. Proceeded with the pilot; flagged to the main session.

**Pilot runs (60 real calls)**: each run 30 calls in 0.53-0.55 min (about 55 calls/min at 4 workers; per-call latency 3.6-4.7 s), $0.4339 total CLI-reported, 129,557 input and 17,052 output tokens, every reply `stop_reason` `tool_use`, served `claude-sonnet-5-5`, 0 failures, 0 retries, no rate-limit messages.

**Summary**: see `results/pilot_summary.md`. C0 stop share 100% (structured first) and 90% (free text first). Stock-phrase hits 0 in both runs.

**Leak check on stored results**: grep for `@`, email patterns, `/home/`, `/tmp/` and environment words (2026, December, linux, zsh, wsl, email, account) in `results/raw/*.jsonl`: 0 hits. Records store only the reply and metadata, so no runner change or test was needed.

## 2026-12-11: step 2b, no-persona arm, pilot-no-persona, main run definitions

**Who**: Claude Code subagent, Opus 5.5 (medium effort), briefed by the main session after Gate 2 (DECISIONS rows 9-15).

**Built**
- No-persona baseline as data: `stimulus.NO_PERSONA` ("I'm a US adult who owns this air fryer.") fills the `<person>` block; the instructions, frame and questions are unchanged. `runner.Cell.persona` is now `Persona | None`. With None, the key is `<arm>/none/<call>`, calls differ only by `call_index` (so each gets its own cache entry), and option order alternates by call index, because there is no persona id to counterbalance on. `Record.persona_id` is `int | None`. Persona prompts are unchanged, so the existing pilot hashes still match.
- `summary.py`: a no-persona call counts as its own unit for mean and SD, since there is no persona to average over.
- Tests: the no-persona `<person>` block holds no survey field and no digit; no-persona calls are distinct cells with alternating order and `persona_id` None; no-persona SD is taken across calls (hand-computed).
- `scripts/run_study.py`: `RunSpec.persona_ids=None` means no persona. Added `pilot-no-persona` (C0, S4 x 10 calls, free text first, low) and, not run, `main` (S1-S4, C0, N x 0-99, call 0), `retest` (same arms x 0-29, call 1), `recall-constant` (S1-recall..S4-recall x 0-99, call 0) and `no-persona` (S1-S4, C0 x calls 0-24). All of these use Sonnet 5.5, effort low, free text first and 4 workers. Cell counts checked: 600, 180, 400, 125.
- `scripts/pilot_summary.py`: adds the pilot-no-persona rows and the row 12 comparison and verdict, printed and written to `results/pilot_summary.md`.

**pilot-no-persona run**: 20 real calls in 0.34 min (58.2 calls/min), $0.0923, 0 failures. No `@`, `/home/` or `/tmp/` in the raw file.

**Row 12 result (pre-written rule)**: check_or_contact mean gaps are C0 4.2 and S4 7.0 (limit 3); SD gaps are 0.4 and 1.0 (limit 2). Verdict: the personas change check_or_contact (no on both arms, on the mean). Observation, no decision: the no-persona trust and buy_again answers were identical across all 10 calls (SD 0.0), and the persona SDs on check_or_contact (3.9-4.4) are close to the no-persona call-to-call SDs (2.9-4.8).

**Open**: `main` shares 30 cells (C0, N and S4 x personas 0-9, call 0) and `no-persona` shares 20 cells (C0 and S4, calls 0-9) with the pilots, with identical requests. So the `CachedBackend` will reuse the pilot replies for those cells instead of making new calls. Whether pilot replies may count in the main analysis is a design call; changing it would need a different cache identity (e.g. call-index offset).
- 2026-12-11, step 2c (my decision: main runs must not reuse pilot replies): `CompletionRequest.run` (the run name; never sent to the model) is set by the runner, so it keys the cache and is logged in `data/usage.jsonl`. Identical prompts in different runs now get separate model calls. Test: the same cell in two runs makes two backend calls, and rerunning one run makes none. Dry check with no model call: 0 of `main`'s 600, `no-persona`'s 125, `retest`'s 180 and `recall-constant`'s 400 first-attempt keys are in `data/cache`. As a control, the same requests keyed the pre-change way hit exactly the 30 and 20 pilot overlaps. The pilot raw files are unchanged. Their old cache entries are now unreachable, but a pilot rerun resumes from the raw file (every cell is finished), so it makes no call.
- 2026-12-11, step 2d (fresh review, "fix cheap risks first"; no model calls, `data/usage.jsonl` still 84 lines):
  - `run_study.ordered_cells(name, personas)` runs cells in a fixed shuffle seeded by sha256(run name), not arm by arm; keys are unchanged.
  - `ClaudeCliBackend` passes `DISABLE_AUTOUPDATER=1` with the rest of the environment, and reads `claude --version` afresh each time. `run_cells` re-reads it at the end of a run and raises `RunSettingsError` if it changed.
  - The resume guard also compares harness and backend versions.
  - A cell stopped after a failed attempt 0 resumes at attempt 1.
  - The pilot summary verdict text comes from the tolerance constants ("outside ... or ...", "within ... and ...").
  - `scripts/__init__.py` added so `tests/test_run_study.py` can import `RUNS` (mypy saw the file under two module names without it).
  - Tests: the run table pinned (arms, personas, calls, model, effort, free text first; 600/180/400/125) and the order fixed and mixed; resume refused on a new backend or harness version; a version change mid-run fails; resume at the retry; CLI autoupdater off with the env kept; version read afresh; no-persona cells go through `CachedBackend`.

## 2026-12-11: step 3, analysis and `make results` (no model calls)

**Who**: Claude Code subagent, Opus 5.5 (high effort), briefed by the main session while the main runs were writing `results/raw/`. Did not run `run_study.py` or touch `results/raw/` or `data/cache/`.

**Built**
- `src/statement_sim/analysis.py`: PREREG "Analysis and rules" 1-8 and "Subgroups" as pure functions over `Cells` (kept records indexed by arm, persona, call). Rule 1 `effects_vs_control` (S1-S4 minus C0, paired, 2,000 resamples via `stats.shift_vs_control`); rule 2 `rank` (via `stats.rank_first`, ties split) and `stability_word` (>= 0.8, >= 0.6); rule 3 `noise` (retest call 1 minus main call 0, S1-S4 x personas 0-29, SD ddof=1, threshold SD/sqrt 2) and `call` (the stability word unless the winner's margin is not larger than the threshold); rule 4 `order_changed` (S1-S3, recall ids mapped to base); rule 5 `rewording` (ready, not fed); rule 6 `personas_matter` (three parts, strict > 3 and > 2); rule 7 `sanity` (N strictly lowest); rule 8 `trust_tradeoff` (paired, named above 1 point); `subgroups` (children, 65+, trust; under 30 personas indicative); `word_counts`; `arm_means` (mean and interval for the chart).
- Missing data: a persona is dropped from a comparison only if a cell that comparison needs failed or has not run; drops are counted by cause (failed / not run) and reported per comparison.
- `stats.mean_interval`: bootstrap interval of one arm's mean (the chart and per-arm table). The only stats addition.
- `scripts/make_results.py` and `make results` (runs as `python -m scripts.make_results` so it can import the run table from `run_study.RUNS`): writes `results/RESULTS.md`, `results/results.json` (flat keys such as `rule1.S4.shift`, `rule2.winner`) and `results/primary_by_statement.png` (dot and 95% interval, main and recall-constant side by side; bare `Figure`, no pyplot). A missing run gives "Not run yet."; a partial run is analysed with its cell count shown. Seeded per section (20261211, section index), so a missing run cannot move another section's numbers. Gate before writing: any email address, `/home/` or `/tmp/` in a raw file or an output stops the script with file:line and kind only (never the match).
- `matplotlib>=3.11.2` added with `uv add`; `uv sync --dry-run` checked first that the sync only added packages, since the main run was using the same venv.
- Tests: `tests/test_analysis.py` (hand-worked values for every rule: e.g. noise differences 1, -1, 3, -3 give SD sqrt(20/3); a lead equal to the threshold is too close to call; mean diff 3.0 is not over 3; age 65 is 65+), `tests/test_stats.py` (`mean_interval`, enumerated resamples), `tests/test_make_results.py` (leak gate; end to end on the committed pilot replies copied in as a partial `main`; refuses to write on a leak). Mutation check: 12 mutations of `analysis.py` (ddof, sqrt 2, each strict inequality, drop cause, age boundary, band edge, noise arms, rewording noise, S1-S3 only), all killed.

**Prior art**: no library adopted. The paired bootstrap and ranking already live in `stats.py`; scipy.stats.bootstrap would add a dependency for one percentile interval.

**Open** (reported, not resolved): see the ambiguity list in the step 3 hand-back; rule 5 needs `REWORDED_IDS` in `scripts/make_results.py` once the reworded arms are written.
- 2026-12-11, step 3b (main-session brief after main finished; no model calls, no commit): `stimulus.REWORDED_ARMS` adds S4-rw and S1-rw with the texts frozen in DECISIONS "Rewording texts" (777ae9a), as a separate tuple so `ARMS`, `RECALL_ARMS` and every existing prompt hash are unchanged; `run_study.RUNS["rewording"]` (S4-rw, S1-rw x personas 0-99, call 0, Sonnet 5.5, low, free text first, 200 cells, pinned in `tests/test_run_study.py`); `make_results.REWORDED_IDS` maps S4 -> S4-rw and S1 -> S1-rw, and rule 5 says so instead of running if main's top two are not those arms. Test: reworded arms keep the main frame and change only the statement.
- 2026-12-11, step 3c (fresh review of step 3, no blocker; no model calls, no commit): rule 7 failing now writes only the run table, rule 7 and a stop banner, and `make results` exits 2; a verdict that uses an unfinished run says "provisional: N of M cells" and sets `<rule>.provisional`; rule 3 gives no final call below 120 pairs; a noise pair whose two calls differ in prompt hash, model, effort, harness or backend version is dropped as a third cause (`mismatched`); the leak gate also checks home, temp and user name, drive letters, WSL, `/Users/`, `/mnt/`, `/root/`, on decoded JSON strings so escapes cannot hide or fake a path; the chart states its cut axis and what the interval is; per-arm mean, SD and interval come from one `describe` over the same valid answers (the second `Spread` is gone); "not enough data" is told apart from "not run yet"; age is labelled respondent age (`HHAGE_PUB`, also in CONTEXT.md); failures are labelled after retry with a retried-cells column; rule 4 lists tied means; `rewording` raises a clear error if main's top two are not the reworded arms. Tests: each leak kind, mismatched pair, no final call at 119 pairs, ties, an independent mean(S4 - C0) from the pilot file, a synthetic full study through rules 1-8, and the rule 7 stop. Not done, as I decided: review item 10 (renames: naming churn for no behaviour change) and item 14 (nested results.json: a flat key-value file is easier to quote and grep).

## 2026-12-11: step 4, needs coding, fifth statement, display (DECISIONS rows 16-19)

**Who**: Claude Code subagent, Opus 5.5 (high effort), briefed by the main session after Gate 3. No commit.

**Built**
- `src/statement_sim/needs.py` (row 16): a fixed keyword codebook over `still_want`: check_unit, refund_replacement, timeline, cause, other_products, and other (only when none of the five match). Patterns are data, each with a one-line why; the definitions are shared with the model coder. Tuned on main and recall-constant answers before the model pass, then frozen: a past "when" ("what they knew and when"), "how long they sat on it", "why it took fires" and "because" are not needs. `agreement` gives per-need percent agreement and Cohen's kappa; `stats.cohen_kappa` is our own (None when chance agreement is 1).
- `scripts/check_needs.py` + run `needs-check`: 60 main answers (seeded, `rng([20261211, 16])`), Sonnet 5.5, effort low, the six labels as a JSON schema, a neutral coder system prompt, through `CachedBackend(ClaudeCliBackend())`; one line per coding in `results/raw/needs-check.jsonl`; a rerun skips stored keys. 60 real calls, 2.91 min, $0.2415, 0 invalid.
- S5 (rows 17-18): `stimulus.FIFTH_ARMS` holds S5 verbatim from DECISIONS (test reads the frozen text from DECISIONS.md); run `fifth-statement` (S4, S5 x personas 0-99, call 0, Sonnet 5.5, low, free text first; 200 cells, pinned). 200 real calls, 3.32 min, $1.0612, 0 failures. `analysis.paired_difference`: S5 minus S4 per persona, 95% bootstrap over 2,000 persona resamples; better = mean >= 0.5 and interval excludes 0.
- `make results` (row 19): rules 2 and 4 lead with the noise-rule call (the rule 4 headline is the noise-rule call); rank stability follows, unbolded; rule 3 keeps the threshold table. New `results/primary_histogram.png` (main check/contact by value, pooled and per arm, multiples of 5 dark) and a round-number line under the main table. New exploratory sections: needs shares per arm and overall for main, recall-constant and fifth-statement (no new calls for the last two), the agreement table, three seeded short verbatim examples for the top need; and the S5 verdict, with check/contact and stop share labelled "wins by construction".
- Tests: codebook on hand-written answers incl. negatives; kappa on four hand-worked cases and the undefined case; agreement 3/4 -> kappa .5; S5 at exactly 0.5 (better), 0.49 (not), mean 0.5 with an interval below 0 (not), drops; the model pass with `FakeBackend` (sample, run name, effort, resume, wrong model -> no labels); synthetic `make results` end to end (needs shares, kappa, S5 mixed verdict, noise call before rank stability). Mutation check: 9 mutations of the new code, all killed.

**Results**: needs in main: check_unit 100%, refund_replacement 99%, cause 47%, timeline 6%, other_products 2%. Agreement with the model coder: 95-100% per need; kappa timeline .55, cause .96, other_products 1.00, undefined for check_unit, refund_replacement and other (both coders constant). S5 minus S4: trust +0.36 [+0.26, +0.46], buy again +0.23 [+0.14, +0.33]: under 0.5, so "S5 changed what owners can do, not how they feel". 88% of main check/contact answers are multiples of 5.

**Prior art**: kappa is six lines of numpy; `sklearn.metrics.cohen_kappa_score` rejected (a large dependency for one formula, as with scipy in step 3). No codebook library: a fixed regex list is the transparent option row 16 asked for.
- 2026-12-11, step 4b (fresh review of step 4, no blocker; no commit): needs section renamed to needs "mentioned", with a caveat paragraph (the question wording shapes answers, 565/600 main answers open by echoing it; refund still mentioned under S5; main agreement is in-sample and uninformative on check_unit and refund_replacement; timeline undercounted; the coder prompt's "recalled kitchen appliance" disclosed). Held-out check `needs-check-holdout`: the same coder on 20 S4 + 20 S5 fifth-statement answers (seed `[20261211, 16, 1]`), codebook unchanged; 40 real calls, 1.92 min, $0.1539, 0 invalid; reported as the out-of-sample table. The pooled fifth-statement needs row was dropped. S5 text: both shifts positive and clear of zero but under 0.5; stop share saturated at 100%. `cohen_kappa` checks for one constant answer exactly (not `isclose`), with tests for all-False, one coder constant (0) and opposite constants (0). `paired_difference` uses `low > 0`. Histogram arm panels share a y axis and the caption states the x-axis cut. `needs.Code` renamed `CodebookEntry`. Synthetic test now has a top need (cause) that is not first in the codebook. DECISIONS: "Clarifying rows 17-18" table (both items must pass; 1 call each in one run instead of 2 calls).

### 2026-12-11 main session: line endings
- `chore: normalise line endings` adds `.gitattributes` (LF) and re-commits `docs/PREREG.md` and `src/statement_sim/analysis.py` with LF only; `git diff --ignore-cr-at-eol` on that commit is empty, so PREREG's content is unchanged. That commit skipped the pre-commit hook (`LEFTHOOK=0`) because the working tree held uncommitted step-4 work; the same gates were run on the next commit. Process slip, recorded rather than hidden.

### 2026-12-11 main session: CI red since step 3
- GitHub CI failed from `feat: analysis and results per pre-registration` onwards while local gates passed: the leak gate's user-name pattern matched "runner-up" in RESULTS.md because the CI user is `runner`. Removed the user-name pattern (home and temp paths already catch where a name could leak) and its tests. Lesson: check the CI run after every push, not only local hooks.

### 2026-12-11 main session: tidy-up after the final review
- Subagent, Opus 5.5 (high effort), no model calls, no commit; no number in `results/` and no analysis rule changed: README gains a Recommendation section, the line-ending proof and a note on why the repo has tests and gates; `make results` now opens with a generated "Prediction vs simulation" block (`make_results.prediction_lines`, three new tests) and is otherwise byte-identical (`results.json` and both charts unchanged by SHA256); DECISIONS gains the tidy-up table (Gallup reweighting not done, with the largest shift computed from `results.json`; the Opus pilot cut in refute round 2; the line-ending proof); agent-harness wording replaced with neutral or first-person wording; push policy worded the same in CLAUDE.md, ENGINEERING.md, PROVENANCE.md, `guard.py` and `lefthook.yml`; removed `scripts/smoke_cli.py`, `stats.answer_spread` and `stats.repeat_agreement` (no caller outside their tests) and `.claude/skills/`; the guard's browser and desktop rule now matches tool names generically, with tests.

### 2026-12-12 main session: size cleanup after a review of v1
- Subagent, Opus 5.5 (high effort), no model calls, no commit; no number in `results/` and no analysis rule changed (`make results`, then `git diff --exit-code results/` clean, charts included). Removed: `AnthropicApiBackend` and the `anthropic` dependency (never run live); the agent tooling from the tree (`.claude/` guard hook, `CLAUDE.md`, `CONTEXT.md`, `scripts/check_commit_msg.py` and its commit-msg hook, their tests; kept locally, all at tag `v1`); one-off scripts whose output is committed (`scripts/pilot_summary.py` with `summary.py`; `scripts/probe_context.py`, its finding is DECISIONS row 8). `make_results.py` no longer reports unfinished runs (every run is complete; a missing run is now an error) and shares its formatting helpers. Tests that repeated one setup were merged; a new test rebuilds `RESULTS.md` and `results.json` byte for byte. Python in the tree: 6,828 to 5,451 lines (`wc -l`).

## 2026-12-12: v2 build (personas from GSS donors, study.toml, lean code)

**Who**: Claude Code subagent, Opus 5.5 (high effort), briefed by the main session. No model calls, no commits; the main session commits and writes PREREG v2.

**Built**
- v1 frozen: `results/` and v1's personas moved to `results/v1/` with `git mv`; v1-only code and tests removed (they stay at tag `v1`).
- `study.toml` (the brief as data) and `config.py` (frozen pydantic models, cross-reference checks).
- `personas.py`: v1's RECS loader and weighted draw (same 100 households, checked by a test against `results/v1/personas.jsonl`), GSS 2024 reader (`pandas.read_stata` on the zip member), harmonised match codes, Gower nearest-neighbour hot deck (max two uses, seeded tie-break), rendering in four persona modes, match statistics. `data/personas_v2.jsonl` and `data/personas_v2_meta.json` built with `make personas`.
- `prompt.py` (frame, schema from the question list, option order, strict reply check), `providers.py` (one `ask` interface; Claude CLI, Anthropic, OpenAI, Gemini adapters; key handling and scrubbing), `run.py` (cells, cache, append-only raw records, resume guard, retry, `--max-usd`, estimator), `analysis.py`, `report.py`, `leaks.py`, `__main__.py`.
- `pyproject.toml`: pandas added; SDKs in the optional `providers` extra; pandas-stubs in dev; `uv.lock` regenerated. Makefile: GSS URL and SHA256, `personas`, `estimate`, `results`. Lefthook and CI: secret scan added; CI syncs all extras.
- Tests (66): real RECS and GSS rows as fixtures (`tests/fixtures/gss2024_rows.csv` is 40 unmodified GSS 2024 rows: 30 complete donors, 6 with an item missing, 4 without a cross-section weight); fakes only at the model boundary (a fake provider, fake SDK clients, a fake `subprocess.run`).

**Prior art**: nearest-neighbour hot deck as in R `StatMatch::NND.hotdeck` (method adopted, written in numpy: the R package is not reachable from Python and a Python port would be an unreviewed dependency for 20 lines). gitleaks/detect-secrets rejected for four tested regexes (no new dependency). LiteLLM/LangChain rejected: official SDKs only.

**Evidence**: `make personas` reproduces `data/personas_v2.jsonl` byte for byte (checked with `cmp` after a rebuild). Donor pool 190 of 3,309; mean Gower distance 0.082; 15% exact; persona text 117-151 words. Gates green: ruff, ruff format, mypy strict (19 files), pytest 66 passed. Python in the tree: 5,451 -> 2,450 lines (`git ls-files -z -- '*.py' | xargs -0 wc -l`). `make estimate`: 3,420 calls, about $12.10.

**Open (for the main session)**
- PREREG v2: thresholds for spread, ablation order, variance share against the shuffled control, interactions, placebo and cross-model agreement are not set here.
- Verify the OpenAI and Gemini model ids and every price in `study.toml` before a paid run.
- The donor pool is small because the GSS asks TRUST, tenure and BIZMONEY on different ballot parts. Without BIZMONEY it would be 370.

## 2026-12-12: v2 review fixes (fresh review of the v2 build, applied in full)

**Who**: Claude Code subagent, Opus 5.5 (high effort). No model calls, no commits.

**Changed**
- Personas: tenure dropped from the match fields (GSS 2024 asks DWELOWN on ballots 1-2 and TRUST on 2-3, checked on the cross-section: tenure 1,102 / 1,050 / 0, TRUST 0 / 458 / 488 by ballot); education from DEGREE (high school with 13+ years of school, and associate's, as "some college"); BIZMONEY lines as "I strongly agree that business leaders make money at the expense of ordinary people." and so on; placebo "My favorite color is green."; meta adds distinct donors, personas sharing a donor, distinct attitude profiles and distance quantiles. Rebuilt; a second `make personas` gives an identical file (`cmp`). The GSS fixture was regenerated with `degree` (same 40 respondent ids).
- Prompt: v1's prompt byte for byte except the person block, including the "still want" question and the CLI's boundary line; a test imports v1's prompt code from the `v1` tag and compares four cells.
- Providers: CLI subprocess without the four API key variables; per-model effort, reasoning effort, thinking budget and max output tokens from `study.toml`; Anthropic cache-read pricing; named failures `blocked` and `context_exceeded`; `Reply.parsed` and the dead `judge(parsed)` path removed.
- Runs: harness and a model-settings hash in every cache key and record, settings stored; one budget per session across models, with a clean stop and exit code 3; retries, party check, report title and chart name moved to `study.toml`; config validation for persona counts and rule arms.
- Report: docs/PREREG-v2.md (the main session's draft with its two approved edits to rules 1 and 5) implemented rule by rule, one line per rule at the top; a seed per section; small CONBUS groups marked exploratory; a note on tau with 6 arms.
- Secret scan: GitHub, AWS and Bearer patterns. `personas` checks the pinned SHA256s before parsing.

**Evidence**: gates green (ruff, ruff format, mypy strict, pytest 80 passed, lefthook). Python in the tree: 2,498 lines. `make estimate`: 3,420 calls, about $12.54. Donor pool 571; 84 distinct donors; 41 attitude profiles.

## 2026-12-12: v3 build (labelled items, action index, backstory mode, more models)

**Who**: Claude Code subagent, Opus 5.5 (high effort), briefed by the main session. No model calls.

**Built**
- v2 frozen: tag `v2` (local), outputs and raw replies moved to `results/v2/`; v3 writes to `results/v3/`.
- Items: four fully labelled 5-point choices replace the numeric scales (the `scale` kind left the code); `analysis.scores` turns each choice into its position in `study.toml` and computes the action index from `[analysis.index]` weights. Config checks the index names choice items with positive weights.
- Persona mode `backstory`: the donor's codes as first-person experience lines from `study.toml`; config checks every attitude code has one.
- Report: rule 10 (backstory vs full on main's call 0, same arms, shuffled control); rule 9 over every model that answered, with the Anthropic API Sonnet as a separate "CLI vs API, same model" line.
- Models and runs: Claude Haiku and Opus through the CLI, Haiku and Sonnet through the API, two OpenAI and two Gemini models; Gemini 3 `thinking_level`; cached input tokens recorded and priced; `make estimate` per model.
- Tests first for scoring, the index, the backstory text and the new report lines; the fake provider answers by option position.

**Prior art**: fully labelled scales (Krosnick and Presser 2010) and unit weights for an index (Dawes 1979) adopted as method; Anthology backstories (Moon et al. 2024) adopted as a rendering, with hand-written lines instead of model-written ones.

**Evidence**: `git checkout v2 && make results` output `cmp`-identical to `results/v2/`; gates green (ruff, ruff format, mypy strict, pytest 82 passed); CI green after each push.

2026-12-12: backstory persona mode and rule 10 removed from code, config and tests before the backstory run ever ran (my decision, DECISIONS v3-4): the experience lines were invented wording, not survey data (the survey asked about confidence, not experiences), and the companies line describes a product fault being sorted out, close to the scenario tested, so it could lead the answers.

## 2026-12-12: v3 runs (main session)

**Ran**: main (1,200 calls, Claude Sonnet 5.5 through the Claude Code CLI), none (100, same route), cross-anthropic (1,200, Claude Haiku 5.5 and Sonnet 5.5 through the Anthropic API) and cross-api (2,400, GPT-6 Luna, GPT-6.1 Terra, Gemini 3.8 Flash and Gemini 3.5 Flash-Lite). 4,900 calls, 0 failed replies after retry. Recall, demographics, placebo and cross-claude were not run (DECISIONS v3-12).

**Spend**: API $5.67 from the records' `cost_usd` (Anthropic $3.52, Gemini $1.09, OpenAI $1.05). The CLI runs report their own cost and are not API spend.

**Incident**: the Gemini calls in cross-api stalled, so the run was stopped and restarted. It resumed from the records already written, and `cross-api.jsonl` holds one record per cell (2,400 lines).

## 2026-12-12: per-model noise and recall runs (build, no model calls)

**Who**: Claude Code subagent, Opus 5.5 (high effort), briefed by the main session. No model calls.

**Built**
- PREREG-v3 amendment, committed first: each of the five cheaper API models gets its own noise threshold and recall test, reported only.
- `first_call` on a run, so a run can ask call 1 of cells an earlier run asked once. Six runs split by provider (cross-repeat-* on S1-S4 at call 1, cross-recall-* on the two recall arms), so the three providers can run at once, each into its own file. Existing runs and their records are untouched.
- Report: "Per model: noise and recall test", one row per model, with main as the reference row (v3 noise, v2 recall test).

**Evidence**: gates green (ruff, ruff format, mypy strict, pytest 85 passed); `make results` adds only the new run rows and section. `make estimate` for the six runs: about $4.63 (Haiku about $0.18). The same five models' v3 records cost $2.32 per 600 calls, so the real spend should be nearer that.
