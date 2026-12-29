"""Theme -> short chronicle, one drawn piece at a time, with the model's bets for each piece.

The bets come from Ollama's logprobs: the model's own percentages, before temperature.
Temperature, TOP_K and TOP_P only change how the piece is drawn from them.
"""

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import httpx

from textgen import config

SYSTEM_PROMPT = """You write short chronicles: light, personal prose about an everyday scene, in English.
Write exactly three paragraphs about the theme the user gives. No title, no introduction, no closing note."""

_client = httpx.Client(base_url=config.OLLAMA_URL, timeout=300)


@dataclass
class Bet:
    piece: str
    probability: float  # 0..1


@dataclass
class Piece:
    text: str
    probability: float  # the model's bet on the piece that was drawn
    bets: list[Bet]  # the strongest bets, best first

    @property
    def favourite(self) -> bool:
        """True when the draw picked the strongest bet."""
        return bool(self.bets) and self.text == self.bets[0].piece


@dataclass
class Finished:
    reason: str  # "stop": the model drew its end piece; "length": MAX_PIECES reached


@dataclass
class Result:
    text: str
    pieces: list[Piece] = field(default_factory=list)
    reason: str = ""

    @property
    def surprises(self) -> int:
        return sum(not p.favourite for p in self.pieces)


def request_body(theme: str, temperature: float) -> dict:
    return {
        "model": config.MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": theme}],
        "stream": True,
        "logprobs": True,
        "top_logprobs": config.TOP_BETS,
        "options": {"temperature": temperature, "top_k": config.TOP_K, "top_p": config.TOP_P,
                    "num_predict": config.MAX_PIECES},
    }


def _piece(entry: dict) -> Piece:
    bets = [Bet(b["token"], math.exp(b["logprob"])) for b in entry.get("top_logprobs", [])]
    return Piece(entry["token"], math.exp(entry["logprob"]), bets)


def stream(theme: str, temperature: float = config.TEMPERATURE) -> Iterator[Piece | Finished]:
    """Yield each drawn piece as the model produces it, then one Finished."""
    theme = theme.strip()
    if not theme:
        raise ValueError("give a theme")
    with _client.stream("POST", "/api/chat", json=request_body(theme, temperature)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            for entry in chunk.get("logprobs") or []:
                yield _piece(entry)
            if chunk.get("done"):
                yield Finished(chunk.get("done_reason", "stop"))
                return


def generate(theme: str, temperature: float = config.TEMPERATURE,
             on_piece: Callable[[Piece], None] | None = None) -> Result:
    """Collect the whole text; on_piece(piece) is called as each piece is drawn, for live display."""
    result = Result("")
    for item in stream(theme, temperature):
        if isinstance(item, Finished):
            result.reason = item.reason
        else:
            result.pieces.append(item)
            if on_piece:
                on_piece(item)
    result.text = "".join(p.text for p in result.pieces)
    return result


def first_split(a: Result, b: Result) -> int | None:
    """Index of the first piece where the two texts differ; None if they are identical.

    Up to that index both runs read the same text, so the model's bets there should match:
    the difference comes from the draw (or, rarely, from tiny differences in the arithmetic).
    """
    for n, (x, y) in enumerate(zip(a.pieces, b.pieces)):
        if x.text != y.text:
            return n
    if len(a.pieces) == len(b.pieces):
        return None
    return min(len(a.pieces), len(b.pieces))
