"""Inside the model: run llama3.2:3b itself, on the CPU, to see what Ollama does not show.

Ollama only sends back the final bets. Here the same weights (the file Ollama runs) are loaded
with `transformers`, so the page can show the pieces and their numbers, the coordinates of each
piece, where the last piece looks, and what the model would bet if it stopped after each layer.

Needs the optional group (`uv sync --group inside`) and the model file (see FETCH_COMMAND).
"""

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

from textgen.generate import Bet

MODEL_FILE = Path(os.environ.get("TEXTGEN_MODEL_FILE", "~/.cache/textgen/llama3.2-3b.gguf")).expanduser()

# The weights layer of llama3.2:3b in Ollama's volume (from its manifest); 1.9 GB, 4-bit.
FETCH_COMMAND = (
    "mkdir -p ~/.cache/textgen && docker cp from-prompt-to-token-ollama-1:/root/.ollama/models/blobs/"
    "sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff ~/.cache/textgen/llama3.2-3b.gguf"
)

PACKAGES = ("torch", "transformers", "gguf", "accelerate")


def missing() -> str | None:
    """What is missing to run the model here, or None when everything is in place."""
    absent = [p for p in PACKAGES if importlib.util.find_spec(p) is None]
    if absent:
        return f"The packages {', '.join(absent)} are not installed. Run: uv sync --group inside"
    if not MODEL_FILE.exists():
        return f"The model file is not at {MODEL_FILE}. Copy it from Ollama's volume: {FETCH_COMMAND}"
    return None


@dataclass
class Layer:
    """What the model would bet if it stopped after this layer (0: before any layer)."""

    number: int
    bets: list[Bet]
    final_favourite: float  # this layer's bet on the piece that wins after the last layer


@dataclass
class Neighbour:
    piece: str
    similarity: float  # cosine: 1 same direction, 0 unrelated


@dataclass
class Look:
    pieces: list[tuple[int, str]]  # (number in the dictionary, text), the start piece first
    coordinates: list[list[float]]  # the first few coordinates of each piece, before any layer
    size: int  # how many coordinates each piece has
    attention: list[list[float]]  # [layer][piece]: share of the last piece's attention, averaged over heads
    layers: list[Layer]
    bets: list[Bet]  # the final bets, the same kind Ollama sends back


class Model:
    """A loaded model and its tokenizer. Only uses encode(), decode() and bos_token_id of the tokenizer."""

    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model.eval()
        self._norms = None

    @property
    def embeddings(self):
        return self.model.get_input_embeddings().weight

    def piece(self, number: int) -> str:
        return self.tokenizer.decode([number])

    def look(self, text: str, top: int = 5, shown_coordinates: int = 8) -> Look:
        import torch

        if not text.strip():
            raise ValueError("the text is empty")
        with torch.no_grad():  # nothing is learned here: no need to keep what training would need
            return self._look(text, top, shown_coordinates)

    def _look(self, text: str, top: int, shown_coordinates: int) -> Look:
        import torch

        numbers = [self.tokenizer.bos_token_id, *self.tokenizer.encode(text, add_special_tokens=False)]
        out = self.model(torch.tensor([numbers]), output_hidden_states=True, output_attentions=True)

        final = out.logits[0, -1].float().softmax(-1)
        favourite = int(final.argmax())

        def bets(probabilities) -> list[Bet]:
            values, ids = probabilities.topk(top)
            return [Bet(self.piece(int(i)), float(v)) for v, i in zip(values, ids)]

        layers = []
        hidden = out.hidden_states  # before any layer, then after each one; the last is already normalised
        last = self.model.get_output_embeddings()
        norm = self.model.model.norm
        for n, state in enumerate(hidden[:-1]):
            probabilities = last(norm(state[0, -1])).float().softmax(-1)
            layers.append(Layer(n, bets(probabilities), float(probabilities[favourite])))
        layers.append(Layer(len(hidden) - 1, bets(final), float(final[favourite])))

        start = self.embeddings[numbers].float()
        return Look(
            pieces=[(n, self.piece(n)) for n in numbers],
            coordinates=start[:, :shown_coordinates].tolist(),
            size=start.shape[1],
            attention=[a[0, :, -1].float().mean(0).tolist() for a in out.attentions],
            layers=layers,
            bets=bets(final),
        )

    def _vector(self, word: str):
        numbers = self.tokenizer.encode(" " + word.strip(), add_special_tokens=False)
        if len(numbers) != 1:
            pieces = " + ".join(repr(self.piece(n)) for n in numbers)
            raise ValueError(f"{word.strip()!r} is not one piece but {len(numbers)}: {pieces}")
        return numbers[0], self.embeddings[numbers[0]].detach().float()

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity of the coordinates of two one-piece words: 1 same direction, 0 unrelated."""
        import torch

        _, va = self._vector(a)
        _, vb = self._vector(b)
        with torch.no_grad():
            return float(torch.nn.functional.cosine_similarity(va, vb, dim=0))

    def neighbours(self, word: str, count: int = 8) -> list[Neighbour]:
        """The pieces whose coordinates point most nearly the same way as the word's (the word excluded)."""
        import torch

        number, vector = self._vector(word)
        with torch.no_grad():
            return self._neighbours(number, vector, count)

    def _neighbours(self, number: int, vector, count: int) -> list[Neighbour]:
        import torch

        weights = self.embeddings
        if self._norms is None:
            self._norms = torch.cat([w.float().norm(dim=1) for w in weights.split(8192)])
        scores = (weights @ vector.to(weights.dtype)).float() / (self._norms * vector.norm())
        scores[number] = -1
        values, ids = scores.topk(count)
        return [Neighbour(self.piece(int(i)), float(v)) for v, i in zip(values, ids)]


def load(path: Path = MODEL_FILE) -> Model:
    """Load the model on the CPU: about 1.5 minutes and 9 GB of memory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging

    logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(path.parent, gguf_file=path.name)
    model = AutoModelForCausalLM.from_pretrained(
        path.parent, gguf_file=path.name, dtype=torch.bfloat16, attn_implementation="eager"
    )
    return Model(tokenizer, model)
