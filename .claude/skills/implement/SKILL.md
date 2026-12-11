---
name: implement
description: Build one slice from its grilled plan, test-first, through the repo gates to a local commit. Use when a plan has passed grill-plan (or grilling with the owner) and it is time to write code.
allowed-tools: Read, Grep, Glob, Bash, Write, Edit, Skill
---

Implement the work described in the agreed plan (from `grilling` or `grill-plan`).

1. **Read first**: `CONTEXT.md`, `docs/ENGINEERING.md`, and the modules you touch.
2. **Slices**: one tracer bullet at a time, in the plan's order. Each slice goes red then green: call the Skill tool with "tdd". The plan's seams count as the confirmed seams; test there and nowhere else.
3. **Loop tight**: `uv run mypy src tests` and the single test file after every change; `uv run lefthook run pre-commit` once per slice. A slice is done when its test is green and the pre-commit run is green.
4. **Oracles**: expected values come from ground truth, a hand-worked example, or goldens made by another agent. Never recompute the expected value the way the code does.
5. **Commit** each green slice, test and code together: Conventional Commit, body says why. Nothing is pushed.
6. **Review**: when every slice is green, call the Skill tool with "code-review" (fixed point = the commit before the slice, spec = the plan) in fresh sub-agents that did not write the code.
7. **Decide**: fix every Spec finding and every hard Standards finding; for judgement calls, fix or write one line on why not. One refute round, then decide.
8. **Evidence**: append to `docs/AGENT-LOG.md` the commands run with their output tail, the review summary, and anything parked for the owner. A finding that could recur becomes a lint or test in the same commit series.

Owner away: where a skill says ask or confirm with the user, the plan and the docs answer; anything they do not settle is parked in `docs/AGENT-LOG.md` under "For the owner".

Done when every acceptance point in the plan has its proof in the log entry.

## Learnings

Add a dated line here the same day this skill misfires, and turn it into a check if it repeats.
