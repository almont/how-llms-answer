"""A fake Ollama that streams chat chunks in the real format (one JSON object per line, with logprobs)."""

import json
import math

import httpx
import pytest

from textgen import generate


def entry(token: str, bets: dict[str, float]) -> dict:
    """One logprobs entry: the drawn token and the model's bets (percent of 1)."""
    return {"token": token, "logprob": math.log(bets[token]),
            "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in bets.items()]}


# "The sea" + " hums": the draw takes " hums" although " is" was the favourite.
PIECES = [
    entry("The", {"The": 0.9, "A": 0.1}),
    entry(" sea", {" sea": 0.6, " beach": 0.4}),
    entry(" hums", {" is": 0.7, " hums": 0.2, " was": 0.1}),
]


# The same bets, but the draw takes the favourite " is" at piece 3: "The sea is".
FAVOURITES = PIECES[:2] + [entry(" is", {" is": 0.7, " hums": 0.2, " was": 0.1})]


@pytest.fixture
def ollama(monkeypatch):
    """Serve PIECES one per line (or by_temperature[t] for a request at temperature t) and finish with
    done_reason; returns the request bodies it received."""
    sent = []
    state = {"reason": "stop", "pieces": PIECES, "by_temperature": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        pieces = state["by_temperature"].get(body["options"]["temperature"], state["pieces"])
        lines = [{"message": {"content": e["token"]}, "logprobs": [e], "done": False} for e in pieces]
        lines.append({"message": {"content": ""}, "done": True, "done_reason": state["reason"]})
        return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines).encode())

    monkeypatch.setattr(generate, "_client", httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)))
    fake = type("FakeOllama", (), {})()
    fake.sent, fake.state = sent, state
    return fake
