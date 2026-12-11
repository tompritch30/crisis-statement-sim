"""The only fake in the suite: a stand-in for a model at the Backend seam."""

from collections.abc import Callable

from statement_sim.llm import Completion, CompletionRequest


class FakeBackend:
    """Replies with a fixed text, or one computed from the request, and records every request.

    `served_model` stands in for a backend that answers with a model other than the one asked
    for; `stop_reason` for one that reports a refusal or a cut-off reply.
    """

    version = "fake 1.0"

    def __init__(
        self,
        reply: str | Callable[[CompletionRequest], str] = "ok",
        name: str = "fake",
        served_model: str | None = None,
        stop_reason: str = "end_turn",
    ) -> None:
        self.reply = reply
        self.name = name
        self.served_model = served_model
        self.stop_reason = stop_reason
        self.requests: list[CompletionRequest] = []

    def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        text = self.reply if isinstance(self.reply, str) else self.reply(request)
        return Completion(
            text=text,
            model=self.served_model or request.model,
            stop_reason=self.stop_reason,
            input_tokens=len(request.system.split()) + len(request.prompt.split()),
            output_tokens=len(text.split()),
            cost_usd=None,
            backend=self.name,
        )
