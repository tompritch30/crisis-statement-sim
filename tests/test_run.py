import json
from pathlib import Path
from typing import Any

import pytest

from statement_sim import config
from statement_sim import providers as pv
from statement_sim import run as rn
from statement_sim.__main__ import main
from statement_sim.config import Config
from statement_sim.leaks import SECRETS, find
from statement_sim.personas import Persona, load_personas
from statement_sim.prompt import Failure
from tests.conftest import ROOT
from tests.fakes import FakeProvider, FakeSdk, ns, persona_answer

Study = tuple[Config, list[Persona]]


def test_cells_cover_the_run_in_a_fixed_shuffle(study: Study) -> None:
    cfg, _ = study
    cells = rn.cells(cfg, "main", "m:x")
    spec = cfg.runs["main"]
    assert len(cells) == len(spec.arms) * spec.personas * spec.calls == len({c.key for c in cells})
    assert cells == rn.cells(cfg, "main", "m:x")
    assert cells != sorted(cells, key=lambda c: c.key)
    assert cells[0].key.startswith("m:x/")


def test_a_repeat_run_asks_only_the_second_call(real_cfg: Config) -> None:
    for provider in ("anthropic", "openai", "gemini"):
        name = f"cross-repeat-{provider}"
        got = rn.cells(real_cfg, name, real_cfg.runs[name].models[0])
        assert len(got) == 4 * 100
        assert {c.call for c in got} == {1}
        assert {c.arm for c in got} == {"S1", "S2", "S3", "S4"}


def test_the_per_model_runs_cover_five_models_and_fit_the_anthropic_balance(real_cfg: Config) -> None:
    people = load_personas(ROOT / real_cfg.study.personas)
    calls: dict[str, int] = {}
    usd: dict[str, float] = {}
    for name in real_cfg.analysis.per_model:
        for model, (c, u) in rn.estimate(real_cfg, name, people).items():
            calls[model], usd[model] = calls.get(model, 0) + c, usd.get(model, 0.0) + u
    five = ["anthropic:claude-haiku-5-5", "openai:gpt-6-luna", "openai:gpt-6.1-terra"]
    five += ["gemini:gemini-3.8-flash", "gemini:gemini-3.5-flash-lite"]
    assert calls == dict.fromkeys(five, 4 * 100 + 2 * 100)  # S1-S4 again, then the two recall arms
    assert usd["anthropic:claude-haiku-5-5"] < 0.40  # about $1.3 left on the Anthropic balance


def test_a_run_records_every_call_and_resumes_without_new_calls(study: Study, tmp_path: Path) -> None:
    cfg, personas = study
    fake = FakeProvider()
    kept = rn.run(cfg, "placebo", fake, personas, cache=tmp_path / "cache", workers=2)
    assert len(kept) == len(fake.calls) == 2 * len(personas)
    assert all(r.answer is not None and not r.cached for r in kept.values())
    settings = {"model": fake.id, "effort": "low", "thinking_level": None, "max_output_tokens": 4096}
    assert all(r.settings == settings and r.harness == rn.HARNESS for r in kept.values())
    again = FakeProvider()
    assert rn.run(cfg, "placebo", again, personas, cache=tmp_path / "cache") == kept
    assert again.calls == []
    fresh = FakeProvider()  # a new raw file but the same cache: replies come from the cache
    (cfg.study.results / "raw" / "placebo.jsonl").unlink()
    assert all(r.cached for r in rn.run(cfg, "placebo", fresh, personas, cache=tmp_path / "cache").values())
    assert fresh.calls == []


def test_the_same_cell_in_another_run_is_a_new_call(study: Study, tmp_path: Path) -> None:
    cfg, personas = study
    fakes = FakeProvider(), FakeProvider()
    rn.run(cfg, "placebo", fakes[0], personas, cache=tmp_path / "c")
    renamed = cfg.model_copy(update={"runs": {**cfg.runs, "pilot-2": cfg.runs["placebo"]}})
    rn.run(renamed, "pilot-2", fakes[1], personas, cache=tmp_path / "c")
    assert len(fakes[1].calls) == len(fakes[0].calls) > 0


def test_a_rejected_reply_is_kept_and_retried_once(study: Study, tmp_path: Path) -> None:
    cfg, personas = study
    seen: list[str] = []

    def flaky(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any] | str:
        seen.append(user)
        first = seen.count(user) == 1 and "recalling" in user
        return "I'd rather not." if first else persona_answer(system, user, schema)

    kept = rn.run(cfg, "placebo", FakeProvider(flaky), personas, cache=tmp_path / "c", workers=1)
    lines = [json.loads(x) for x in (cfg.study.results / "raw" / "placebo.jsonl").read_text().splitlines()]
    assert sum(x["failure"] == "no_json" for x in lines) >= 1
    assert all(r.answer for r in kept.values())
    wrong = rn.run(cfg, "demographics", FakeProvider(served="claude-opus-5-5"), personas, cache=tmp_path / "c")
    assert {r.failure for r in wrong.values()} == {Failure.WRONG_MODEL}
    assert {r.attempt for r in wrong.values()} == {1}


def test_resume_refuses_a_changed_prompt_or_provider_version(study: Study, tmp_path: Path) -> None:
    cfg, personas = study
    rn.run(cfg, "placebo", FakeProvider(), personas, cache=tmp_path / "c")
    changed = cfg.model_copy(update={"personas": cfg.personas.model_copy(update={"none": "x", "full": "{attitudes}"})})
    with pytest.raises(rn.RunSettingsError, match="prompt"):
        rn.run(changed, "placebo", FakeProvider(), personas, cache=tmp_path / "c")
    newer = FakeProvider()
    newer.version = "fake 2"
    with pytest.raises(rn.RunSettingsError, match="fake 1"):
        rn.run(cfg, "placebo", newer, personas, cache=tmp_path / "c")
    model = "claude-cli:claude-sonnet-5-5"
    spec = cfg.models[model].model_copy(update={"effort": "high"})
    harder = cfg.model_copy(update={"models": {**cfg.models, model: spec}})
    with pytest.raises(rn.RunSettingsError, match="'effort': 'low'"):
        rn.run(harder, "placebo", FakeProvider(), personas, cache=tmp_path / "c")
    (harder.study.results / "raw" / "placebo.jsonl").unlink()
    other = FakeProvider()  # other settings, other cache keys: every cell is a new call
    rn.run(harder, "placebo", other, personas, cache=tmp_path / "c")
    assert len(other.calls) == 2 * len(personas)


def test_max_usd_holds_across_models_and_a_rerun_resumes(study: Study, tmp_path: Path) -> None:
    cfg, personas = study
    budget = rn.Budget(2.5)
    with pytest.raises(rn.BudgetExceededError):
        rn.run(cfg, "placebo", FakeProvider(cost_usd=1.0), personas, cache=tmp_path / "c", budget=budget, workers=1)
    other = FakeProvider(model_id="openai:gpt-6-luna")  # the next model in the session gets no budget left
    with pytest.raises(rn.BudgetExceededError, match=r"spent \$3\.00 of --max-usd 2\.5"):
        rn.run(cfg, "cross-api", other, personas, cache=tmp_path / "c", budget=budget)
    assert other.calls == []
    assert len(rn.load(cfg, cfg.study.results / "raw" / "placebo.jsonl")) == 3
    finish = FakeProvider(cost_usd=1.0)
    rn.run(cfg, "placebo", finish, personas, cache=tmp_path / "c")
    assert len(finish.calls) == 2 * len(personas) - 3


def test_estimate_counts_every_cell_for_every_model(study: Study) -> None:
    cfg, personas = study
    per_model = rn.estimate(cfg, "cross-api", personas)
    assert list(per_model) == list(cfg.runs["cross-api"].models)
    assert all(calls == 6 * len(personas) and 0 < usd < calls * 0.01 for calls, usd in per_model.values())
    assert per_model["openai:gpt-6-luna"][1] < per_model["openai:gpt-6.1-terra"][1]  # $0.10 vs $1.00 per M input


def test_no_key_reaches_the_cache_or_raw_records(study: Study, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, personas = study
    pytest.importorskip("openai")
    key = "sk-" + "Q7" * 20
    monkeypatch.setenv("OPENAI_API_KEY", key)
    provider = pv.make("openai:gpt-6-luna", cfg.models["openai:gpt-6-luna"])  # a real SDK client holds the key
    text = json.dumps(persona_answer("", "", {"properties": {"action": {"enum": ["Get rid of it"]}}}))
    usage = ns(input_tokens=900, output_tokens=60)
    response = ns(output=[], output_text=text, model="gpt-6-luna", status="completed", usage=usage)
    vars(provider)["_client"] = FakeSdk(ns(**vars(response), incomplete_details=None))  # only the network call is fake
    kept = rn.run(cfg, "cross-api", provider, personas, cache=tmp_path / "c")
    assert all(r.answer for r in kept.values())
    written = [p.read_text() for p in [*tmp_path.rglob("*.json"), *tmp_path.rglob("*.jsonl")]]
    assert written
    assert not any(key in text for text in written)
    assert key not in repr(provider)
    assert not [hit for text in written for hit in find("f", text, SECRETS)]


def test_the_cli_stops_cleanly_at_the_budget(
    study: Study, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, personas = study
    cfg.study.personas.write_text("".join(p.model_dump_json() + "\n" for p in personas), encoding="utf-8")
    monkeypatch.setattr(config, "load", lambda path: cfg)
    monkeypatch.setattr(pv, "make", lambda model, spec: FakeProvider(model_id=model, cost_usd=1.0))
    monkeypatch.chdir(tmp_path)  # the reply cache goes to data/cache under here
    assert main(["run", "placebo", "--max-usd", "2", "--workers", "1"]) == 3
    err = capsys.readouterr().err
    assert "stopped: spent $2.00 of --max-usd 2.0." in err
    assert "Traceback" not in err
