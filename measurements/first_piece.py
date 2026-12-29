"""How much attention goes to the first piece, and does the model need what the start piece sends?

Runs llama3.2:3b here (as the Inside the model tab does) on ten sentences and measures:
1. the share of attention every piece gives the first piece, in each layer (all heads), with the start piece
   and without it (then the first word comes first);
2. the same share weighted by the size of what each piece sends (its value vectors);
3. the favourite next piece when what the start piece sends is zeroed in every layer, against zeroing a word
   in the middle of the sentence.

Needs the inside group and the model file (see README). Loads the model once: about 3 minutes, 10 GB of memory.
Run: uv run python measurements/first_piece.py
Recorded 2026-12-29: 82% to 89% with the start piece, 80% to 88% without; favourite changed 7/10 vs 2/10; see CLAUDE.md.
"""

import torch

from textgen import inside

CASES = [  # sentence, a word in the middle to zero as a control
    ("The capital of France is", " France"),
    ("Where is Hoth?", " is"),
    ("A day at Copacabana beach", " at"),
    ("2 + 2 =", " +"),
    ("def add(a, b): return", "(a"),
    ("The river bank was muddy after the storm, so we", " storm"),
    ("O Rio de Janeiro continua lindo", " de"),
    ("Once upon a time, in a kingdom by the sea, there lived a", " kingdom"),
    ("Photosynthesis converts sunlight, water and carbon dioxide into", " water"),
    ("My grandmother keeps her recipes in a blue notebook that smells of cinnamon and old", " blue"),
]
FROM_LAYER = 3  # layers 1 and 2 spread their attention more; the summary starts at layer 3

model = inside.load()
tokenizer, network = model.tokenizer, model.model
heads = network.config.num_attention_heads
kv_heads = network.config.num_key_value_heads
head_size = network.config.hidden_size // heads

values: dict[int, torch.Tensor] = {}  # what each piece sends, per layer (value vectors)
zeroed = {"position": None}


def keep_and_maybe_zero(layer: int):
    def hook(module, inputs, output):
        if zeroed["position"] is not None:
            output = output.clone()
            output[0, zeroed["position"]] = 0
        values[layer] = output.detach()
        return output
    return hook


for n, layer in enumerate(network.model.layers):
    layer.self_attn.v_proj.register_forward_hook(keep_and_maybe_zero(n))


def pieces(text: str, start: bool = True) -> list[int]:
    numbers = tokenizer.encode(text, add_special_tokens=False)
    return [tokenizer.bos_token_id, *numbers] if start else numbers


def first_piece_shares(numbers: list[int]) -> tuple[list[float], list[float]]:
    """Per layer: attention to the first piece, and that attention weighted by the size of what pieces send."""
    with torch.no_grad():
        out = network(torch.tensor([numbers]), output_attentions=True)
    count = len(numbers)
    attention, weighted = [], []
    for layer, a in enumerate(out.attentions):
        a = a[0].float()[:, 1:, :]  # heads, later pieces, pieces looked at
        size = values[layer][0].float().view(count, kv_heads, head_size).norm(dim=-1)  # pieces, kv heads
        size = size[:, torch.arange(heads) // (heads // kv_heads)].T  # heads, pieces
        sent = a * size[:, None, :]
        attention.append(a[:, :, 0].mean().item())
        weighted.append((sent[:, :, 0] / sent.sum(-1)).mean().item())
    return attention, weighted


def favourite(numbers: list[int], zero: int | None = None) -> tuple[int, float]:
    zeroed["position"] = zero
    with torch.no_grad():
        bets = network(torch.tensor([numbers])).logits[0, -1].float().softmax(-1)
    zeroed["position"] = None
    return int(bets.argmax()), float(bets.max())


def mean(xs: list[float]) -> float:
    return sum(xs[FROM_LAYER - 1:]) / len(xs[FROM_LAYER - 1:])


print(f"1-2. Attention to the first piece, layers {FROM_LAYER}-28, all heads, every later piece "
      "(weighted by the size of what pieces send)")
by_layer = []
for text, _ in CASES:
    with_start, weighted = first_piece_shares(pieces(text))
    without_start, weighted_without = first_piece_shares(pieces(text, start=False))
    by_layer.append(with_start)
    print(f"  {text[:50]:50} start piece {mean(with_start):4.0%} ({mean(weighted):3.0%})"
          f" | no start piece, first word {mean(without_start):4.0%} ({mean(weighted_without):3.0%})")
print("  per layer, mean of the sentences:",
      " ".join(f"{n + 1}:{sum(s[n] for s in by_layer) / len(by_layer):.0%}" for n in range(len(by_layer[0]))))

print("\n3. Favourite next piece: normal | start piece zeroed | middle word zeroed")
kept_start = kept_middle = 0
for text, word in CASES:
    numbers = pieces(text)
    middle = [tokenizer.decode([n]) for n in numbers].index(word)
    normal, start, control = favourite(numbers), favourite(numbers, 0), favourite(numbers, middle)
    kept_start += start[0] == normal[0]
    kept_middle += control[0] == normal[0]
    show = lambda f: f"{tokenizer.decode([f[0]])!r} {f[1]:.0%}"  # noqa: E731
    print(f"  {text[:50]:50} {show(normal):16} | {show(start):16} | {show(control):16} ({word!r})")
print(f"  favourite kept: start piece zeroed {kept_start}/{len(CASES)}, middle word zeroed {kept_middle}/{len(CASES)}")
