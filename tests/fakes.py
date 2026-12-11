"""The only fake in the suite: a stand-in for a model at the Backend seam."""

from statement_sim.llm import Completion, CompletionRequest


class FakeBackend:
    """Replies with a fixed text and records every request it was sent."""

    def __init__(self, reply: str = "ok", name: str = "fake") -> None:
        self.reply = reply
        self.name = name
        self.requests: list[CompletionRequest] = []

    def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        return Completion(
            text=self.reply,
            model=request.model,
            input_tokens=len(request.system.split()) + len(request.prompt.split()),
            output_tokens=len(self.reply.split()),
            cost_usd=None,
            backend=self.name,
        )
