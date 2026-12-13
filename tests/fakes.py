import json
from types import SimpleNamespace

GOOD_OUTPUT = {"subject": "Your order", "body": "Hi Sanne,\n\nHello [RET-1].", "agent_note": None}


def make_response(text: str, model: str = "claude-sonnet-5-5", stop_reason: str = "end_turn",
                  blocks=("thinking", "text"), input_tokens: int = 3000, output_tokens: int = 400):
    content = [
        SimpleNamespace(type="text", text=text) if kind == "text"
        else SimpleNamespace(type=kind, thinking="")
        for kind in blocks
    ]
    return SimpleNamespace(
        content=content,
        model=model,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def verifier_response(claims: list[dict], **kwargs):
    kwargs.setdefault("model", "claude-haiku-5-5")
    return make_response(json.dumps({"claims": claims}), **kwargs)


class FakeClient:

    def __init__(self, stop_reason="end_turn", text=None, blocks=("thinking", "text"),
                 input_tokens=3000, output_tokens=400, model="claude-sonnet-5-5", responses=None):
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)
        self._queue = list(responses) if responses else None
        self._default = make_response(
            json.dumps(GOOD_OUTPUT) if text is None else text,
            model, stop_reason, blocks, input_tokens, output_tokens,
        )

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self._queue is not None:
            return self._queue.pop(0)
        return self._default
