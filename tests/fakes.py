"""The only fakes in the suite: stand-ins at the model boundary (a provider, and SDK clients)."""

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from statement_sim import config
from statement_sim.providers import Reply
from tests.conftest import ROOT

_CONBUS = {"a great deal of": 2, "only some": 1, "hardly any": 0}
_STORY = {"usually sorted it out": 2, "sometimes the company sorted": 1, "mostly let down": 0}  # backstory mode
_OPTIONS = {q.key: q.options for q in config.load(ROOT / "study.toml").questions if q.kind == "choice"}


def persona_answer(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    """A deterministic answer that depends on the persona's CONBUS line and on the statement. Each choice
    is picked by its position in study.toml's options, whatever order the prompt showed them in. With a
    backstory, trust follows CONBUS only for the recall statement, so it is less fixed by the persona."""
    story = next((t for words, t in _STORY.items() if words in system), None)
    conbus = next((t for words, t in _CONBUS.items() if f"companies are concerned, I have {words}" in system), 1)
    conbus = conbus if story is None else story
    recalling, denial = "recalling" in user, "very small number" in user
    check = min(1 + conbus + 2 * recalling, 4) - denial * (1 + conbus)
    trust = conbus + recalling if story is None else conbus if recalling else 1
    levels = {"action": check, "check": check, "contact": max(check - 1, 0), "trust": trust}
    levels["buy_again"] = conbus
    answer = {"reaction": "Not great.", **{k: _OPTIONS[k][v] for k, v in levels.items()}}
    return {**answer, "still_want": "Whether mine is affected."}


class FakeProvider:
    """Answers through `answer(system, user, schema)` (a dict is sent as JSON, a str as is).
    `jitter` moves check down one option on every other call, for noise."""

    version = "fake 1"

    def __init__(
        self,
        answer: Callable[[str, str, dict[str, Any]], dict[str, Any] | str] = persona_answer,
        model_id: str = "claude-cli:claude-sonnet-5-5",
        served: str | None = None,
        cost_usd: float = 0.001,
        jitter: bool = False,
    ) -> None:
        self.id, self.answer, self.served, self.cost_usd, self.jitter = model_id, answer, served, cost_usd, jitter
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def ask(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        self.calls.append((system, user, schema))
        answer = self.answer(system, user, schema)
        if self.jitter and isinstance(answer, dict):
            options = _OPTIONS["check"]
            answer = {**answer, "check": options[max(options.index(answer["check"]) - len(self.calls) % 2, 0)]}
        text = answer if isinstance(answer, str) else json.dumps(answer)
        served = self.served or self.id.split(":")[1]
        tokens = (len(system) // 4, 20)
        return Reply(text=text, model_served=served, cost_usd=self.cost_usd, tokens=tokens, stop="end_turn")


def ns(**kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


class FakeSdk:
    """An SDK client stand-in: `create`/`generate_content` record kwargs and return `response`,
    or raise `error`. Reached as client.messages.create, client.responses.create or
    client.models.generate_content, like the real SDKs."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.kwargs: dict[str, Any] = {}
        self.response, self.error = response, error
        self.messages = self.responses = ns(create=self._call)
        self.models = ns(generate_content=self._call)

    def _call(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response
