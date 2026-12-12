import difflib
import importlib
import json
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

from statement_sim import prompt as pr
from statement_sim.config import Config
from statement_sim.personas import load_personas
from statement_sim.run import Cell, prompt_for
from tests.conftest import ROOT

# Pinned: any change to study.toml's frame, questions, arms or persona text changes this, and a
# resumed run would refuse to mix prompts. Update it only together with a new run name.
S4_PERSONA_0_SHA256 = "2673bf690a3e36ffaf2d854114080f9e8a87c47bcbf993b82615ef921fd28072"
CLI = "claude-cli:claude-sonnet-5-5"


def _v1_stimulus(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """v1's prompt code from the git tag, imported from a temp folder under other module names."""
    for name in ("responses", "stimulus"):
        try:
            show = ["git", "-C", str(ROOT), "show", f"v1:src/statement_sim/{name}.py"]
            source = subprocess.run(show, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("needs git and the v1 tag (CI checks out full history)")
        (tmp / f"v1_{name}.py").write_text(source.replace("statement_sim.responses", "v1_responses"), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp))
    return importlib.import_module("v1_stimulus")


def _lines(system: str, user: str, schema: dict[str, object]) -> list[str]:
    return [*system.splitlines(), "--- user", *user.splitlines(), "--- schema", json.dumps(schema)]


def test_v2_prompts_are_v1_prompts_except_the_persona_block(
    real_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1 = _v1_stimulus(tmp_path, monkeypatch)
    v1_arms = {arm.id: arm for arm in (*v1.ARMS, *v1.RECALL_ARMS)}
    v1_text = {
        p["persona_id"]: p["text"]
        for p in map(json.loads, (ROOT / "results/v1/personas.jsonl").read_text("utf-8").splitlines())
    }
    personas = load_personas(ROOT / real_cfg.study.personas)
    for run, arm, pid in [("main", "S4", 0), ("main", "N", 1), ("main", "C0", 2), ("recall", "S1-recall", 3)]:
        new = prompt_for(real_cfg, run, Cell(CLI, arm, pid, 0), personas)
        person = new.person.removeprefix("<person>\n").removesuffix("\n</person>")
        # 1. The same person text gives v1's prompt byte for byte, and the system prompt v1's CLI sent.
        old = v1.build_prompt(person, v1_arms[arm], pid, free_text_first=True)
        assert (new.instructions, new.person, new.user) == (old.system_prefix, old.system, old.user)
        assert json.dumps(new.schema) == json.dumps(old.schema)
        assert new.sha256 == old.sha256
        assert new.system == f"{old.system_prefix}\n__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__\n{old.system}"
        # 2. Against v1's own persona text, the only changed lines are inside the <person> block.
        v1_prompt = v1.build_prompt(v1_text[pid], v1_arms[arm], pid, free_text_first=True)
        before = _lines(
            f"{v1_prompt.system_prefix}\n{pr.BOUNDARY}\n{v1_prompt.system}", v1_prompt.user, v1_prompt.schema
        )
        after = _lines(new.system, new.user, new.schema)
        start = after.index("<person>")
        changed = [
            (i1, i2, j1, j2)
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=before, b=after).get_opcodes()
            if tag != "equal"
        ]
        assert changed
        assert all(j1 > start and after[j2] == "</person>" for _, _, j1, j2 in changed)


def test_prompt_renders_the_frame_statement_and_person(real_cfg: Config) -> None:
    personas = load_personas(ROOT / real_cfg.study.personas)
    p = prompt_for(real_cfg, "main", Cell(CLI, "S4", 0, 0), personas)
    assert p.sha256 == S4_PERSONA_0_SHA256
    assert p.system.endswith("at the expense of ordinary people.\n</person>")
    assert "We're recalling the affected units" in p.user
    assert "announced a recall" not in p.user
    assert "S4" not in p.user + p.system  # arm ids never reach the model
    recall = prompt_for(real_cfg, "recall", Cell(CLI, "S4-recall", 0, 0), personas)
    assert "a few have caught fire. The company has announced a recall of affected units." in recall.user


def test_option_order_alternates_by_persona_and_the_schema_follows_it(real_cfg: Config) -> None:
    action = next(q for q in real_cfg.questions if q.key == "action")
    even, odd = (pr.schema(real_cfg.questions, i) for i in (2, 3))
    assert even["properties"]["action"]["enum"] == list(action.options)
    assert odd["properties"]["action"]["enum"] == list(action.options[::-1])
    assert even["required"] == ["reaction", "action", "check_or_contact", "trust", "buy_again", "still_want"]
    assert even["properties"]["trust"] == {"type": "integer", "minimum": 0, "maximum": 10}
    assert even["additionalProperties"] is False
    user = pr.build(real_cfg.frame, "x", real_cfg.arms["C0"], real_cfg.questions, 3).user
    assert user.index("- Get rid of it") < user.index("- Keep using it as normal")


GOOD = {"reaction": "Ugh.", "action": "Get rid of it", "check_or_contact": 80, "trust": 3, "buy_again": 2}
GOOD["still_want"] = "A refund."
BAD: list[dict[str, object]] = [{"trust": 11}, {"trust": True}, {"trust": "3"}, {"reaction": " "}, {"extra": 1}]
BAD.append({"action": "Throw it out"})
SHORT = {k: v for k, v in GOOD.items() if k != "still_want"}


@pytest.mark.parametrize(
    ("text", "stop", "verdict"),
    [
        (json.dumps(GOOD), "end_turn", GOOD),
        (json.dumps(dict(reversed(GOOD.items()))), None, GOOD),  # key order is not judged
        (json.dumps(GOOD), "refusal", pr.Failure.REFUSED),
        (json.dumps(GOOD), "max_tokens", pr.Failure.TRUNCATED),
        ("", "blocked", pr.Failure.BLOCKED),
        ("", "context_exceeded", pr.Failure.CONTEXT_EXCEEDED),
        ("  ", None, pr.Failure.EMPTY),
        ("I'd rather not say.", None, pr.Failure.NO_JSON),
        ('{"reaction": "Ugh."', None, pr.Failure.INVALID),
        *((json.dumps(bad), None, pr.Failure.INVALID) for bad in [*({**GOOD, **b} for b in BAD), SHORT, [GOOD]]),
    ],
)
def test_replies_are_answers_or_typed_failures(real_cfg: Config, text: str, stop: str | None, verdict: object) -> None:
    assert pr.judge(text, stop, real_cfg.questions) == verdict
