"""The only fakes in the suite: stand-ins at the model boundary (a provider, and SDK clients)."""

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from statement_sim.providers import Reply

_CONBUS = {"a great deal of": 6, "only some": 4, "hardly any": 2}


def persona_answer(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    """A deterministic answer that depends on the persona's CONBUS line and on the statement."""
    trust = next((t for words, t in _CONBUS.items() if f"companies are concerned, I have {words}" in system), 4)
    check = 60 + 10 * ("recalling" in user) - (5 + 2 * trust) * ("very small number" in user) + 3 * trust
    return {
        "reaction": "Not great.",
        "action": schema["properties"]["action"]["enum"][0],
        "check_or_contact": min(check, 100),
        "trust": trust + ("recalling" in user),
        "buy_again": trust,
        "still_want": "Whether mine is affected.",
    }


class FakeProvider:
    """Answers through `answer(system, user, schema)` (a dict is sent as JSON, a str as is).
    `jitter` adds 0, 1, 2, ... (mod 3) to check_or_contact on successive calls, for noise."""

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
            answer = {**answer, "check_or_contact": answer["check_or_contact"] - len(self.calls) % 3}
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
