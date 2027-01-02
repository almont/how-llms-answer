"""Is much of what the model knows stored in each layer's second step?

Each layer has two steps: the pieces look at each other (attention), then every piece goes through a
calculation on its own coordinates (the second step, an MLP). The explainer says much of what the model learned
is thought to be stored in the second step. This script tests it on llama3.2:3b, run here as the Inside tab does.

Two kinds of sentence:
- facts, whose answer must come from memory ("The capital of Japan is" -> " Tokyo");
- copies, whose answer is in the sentence itself ("one two three one two" -> " three").
For each block of 4 layers, the script zeroes either the second step or the looking step in those layers, and
measures how much of the bet on the right answer is left (1 = untouched), and how often the answer stays the
favourite. If knowledge sits in the second step, zeroing it should hurt facts more than copies.

Needs the inside group and the model file (see README). Loads the model once: several minutes, 10 GB of memory.
Run: uv run python measurements/second_step.py
Another model file: TEXTGEN_MODEL_FILE=~/.cache/textgen/qwen3-4b.gguf uv run python measurements/second_step.py
Recorded 2026-12-29: zeroing the second step in layers 13-20 hurts facts much more than copies; see CLAUDE.md.
Recorded 2026-12-30 with qwen3:4b: the same happens in layers 29-32 of 36, not in the middle.
"""

import statistics

import torch

from textgen import inside

FACTS = [
    ("The capital of France is", " Paris"),
    ("The Eiffel Tower is in the city of", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("Romeo and Juliet was written by William", " Shakespeare"),
    ("The largest planet in the solar system is", " Jupiter"),
    ("The chemical symbol for gold is", " Au"),
    ("The currency of Japan is the", " yen"),
    ("Water is made of hydrogen and", " oxygen"),
]
COPIES = [
    ("one two three one two", " three"),
    ("red green blue red green", " blue"),
    ("Pass the zorp to Mira. Pass the zorp to", " Mira"),
    ("Anna has a cat named Biscuit. Anna's cat is named", " Biscuit"),
    ("The box is purple. What colour is the box? The box is", " purple"),
    ("alpha beta gamma delta alpha beta gamma", " delta"),
]
BLOCK = 4

model = inside.load()
tokenizer, network = model.tokenizer, model.model
layers = network.model.layers
silenced: dict[str, set[int]] = {"second": set(), "looking": set()}


def silence(step: str, n: int):
    def hook(module, inputs, output):
        if n not in silenced[step]:
            return output
        if isinstance(output, tuple):  # attention returns (output, weights)
            return (torch.zeros_like(output[0]), *output[1:])
        return torch.zeros_like(output)
    return hook


for n, layer in enumerate(layers):
    layer.mlp.register_forward_hook(silence("second", n))
    layer.self_attn.register_forward_hook(silence("looking", n))


def answer_bet(text: str, answer: str) -> tuple[float, bool]:
    numbers = model.numbers(text)
    target = tokenizer.encode(answer, add_special_tokens=False)[0]  # the answer's first piece
    with torch.no_grad():
        bets = network(torch.tensor([numbers])).logits[0, -1].float().softmax(-1)
    return float(bets[target]), int(bets.argmax()) == target


def usable(cases):
    kept = []
    for text, answer in cases:
        bet, favourite = answer_bet(text, answer)
        print(f"  {text!r} -> {answer!r}: {bet:.0%}{'' if favourite else '  (not the favourite: left out)'}")
        if favourite:
            kept.append((text, answer, bet))
    return kept


print("Normal bets on the right answer")
groups = {"facts": usable(FACTS), "copies": usable(COPIES)}

blocks = [range(start, min(start + BLOCK, len(layers))) for start in range(0, len(layers), BLOCK)]
print(f"\nShare of the bet left on the right answer (median), and how often it stays the favourite")
print(f"{'layers zeroed':14} {'second step: facts':>20} {'copies':>14} {'looking step: facts':>22} {'copies':>14}")
for block in blocks:
    row = []
    for step in ("second", "looking"):
        silenced[step] = set(block)
        for name, cases in groups.items():
            results = [answer_bet(text, answer) for text, answer, _ in cases]
            left = statistics.median(bet / normal for (bet, _), (_, _, normal) in zip(results, cases))
            stays = sum(favourite for _, favourite in results)
            row.append(f"{left:6.0%} ({stays}/{len(cases)})")
        silenced[step] = set()
    print(f"{block.start + 1:>2}-{block.stop:<11} {row[0]:>20} {row[1]:>14} {row[2]:>22} {row[3]:>14}")
