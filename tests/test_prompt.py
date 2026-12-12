import json
import subprocess
import tomllib
from typing import Any

import pytest

from statement_sim import prompt as pr
from statement_sim.config import Config
from statement_sim.personas import load_personas
from statement_sim.run import Cell, prompt_for
from tests.conftest import ROOT

# Pinned: any change to study.toml's frame, questions, arms or persona text changes this, and a
# resumed run would refuse to mix prompts. Update it only together with a new run name.
S4_PERSONA_0_SHA256 = "2e251e6cb03882326ce9830ad9467f90babdff706c788d9f9b7d7ecb230db703"
CLI = "claude-cli:claude-sonnet-5-5"


def _v2_study() -> dict[str, Any]:
    try:
        show = ["git", "-C", str(ROOT), "show", "v2:study.toml"]
        return tomllib.loads(subprocess.run(show, capture_output=True, text=True, check=True).stdout)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs git and the v2 tag")


def test_v3_keeps_v2s_frame_statements_persona_text_and_free_text_items(real_cfg: Config) -> None:
    v2 = _v2_study()
    assert real_cfg.frame.model_dump() == v2["frame"]
    assert {k: arm.model_dump(exclude_defaults=True) for k, arm in real_cfg.arms.items()} == v2["arms"]
    p = real_cfg.personas
    assert {a: {str(c): line for c, line in codes.items()} for a, codes in p.attitudes.items()} == v2["personas"][
        "attitudes"
    ]
    templates = ("none", "placebo", "demographics", "full")
    assert p.model_dump(include=set(templates)) == {k: v2["personas"][k] for k in templates}
    kept = ("reaction", "action", "still_want")
    now = {q.key: (q.text, list(q.options)) for q in real_cfg.questions if q.key in kept}
    assert now == {q["key"]: (q["text"], q.get("options", [])) for q in v2["questions"] if q["key"] in kept}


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
    even, odd = (pr.schema(real_cfg.questions, i) for i in (2, 3))
    assert even["required"] == ["reaction", "action", "check", "contact", "trust", "buy_again", "still_want"]
    choices = [q for q in real_cfg.questions if q.kind == "choice"]
    assert [len(q.options) for q in choices] == [5] * 5
    for q in choices:
        assert even["properties"][q.key] == {"type": "string", "enum": list(q.options)}
        assert odd["properties"][q.key]["enum"] == list(q.options[::-1])
    assert even["additionalProperties"] is False
    user = pr.build(real_cfg.frame, "x", real_cfg.arms["C0"], real_cfg.questions, 3).user
    assert user.index("- Get rid of it") < user.index("- Keep using it as normal")
    assert user.index("- Completely") < user.index("- Not at all")


GOOD = {"reaction": "Ugh.", "action": "Get rid of it", "check": "Probably will", "contact": "Definitely not"}
GOOD |= {"trust": "A little", "buy_again": "Probably would", "still_want": "A refund."}
BAD: list[dict[str, object]] = [{"trust": 1}, {"trust": "a little"}, {"check": "Probably would"}, {"reaction": " "}]
BAD += [{"buy_again": "Probably will"}, {"extra": 1}, {"action": "Throw it out"}]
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
