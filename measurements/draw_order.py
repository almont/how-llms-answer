"""In which order does Ollama apply top_k, top_p and temperature?

Draws one piece after the raw text "The capital of France is", 80 times per setting (seeds 0-79), and counts
which pieces come out. The top_p values are worked out from the model's own bets, so any model can be tested
(TEXTGEN_MODEL=qwen3:4b uv run python measurements/draw_order.py).

- If temperature acted before top_p, temperature 2 would flatten the bets and let many pieces past any top_p.
- If top_p were taken on the model's original percentages, a top_p just above the favourite's bet would need the
  second bet too.
- If top_k comes first and recalculates the percentages among the pieces it keeps, the favourite alone passes it.

Needs Ollama with the model (docker compose up -d). About 2 minutes.
Run: uv run python measurements/draw_order.py
Recorded 2026-12-29 (Ollama 0.40.15): top_k, then top_p on the recalculated bets, then temperature; see CLAUDE.md.
Recorded 2026-12-30: same order with qwen3:4b.
"""

import collections
import math

import httpx

from textgen import config

TEXT = "The capital of France is"
DRAWS = 80

client = httpx.Client(base_url=config.OLLAMA_URL, timeout=300)


def draw(temperature: float, top_p: float, top_k: int, seed: int, bets: int = 5) -> tuple[str, list[dict]]:
    answer = client.post("/api/generate", json={
        "model": config.MODEL, "prompt": TEXT, "raw": True, "stream": False, "think": False,
        "logprobs": True, "top_logprobs": bets,  # Ollama accepts at most 20
        "options": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "num_predict": 1, "seed": seed},
    }).raise_for_status().json()
    return answer["response"], answer["logprobs"][0]["top_logprobs"]


_, top = draw(0.0, 1.0, 40, 0, bets=20)
favourite, second = top[0]["token"], top[1]["token"]
alone = math.exp(top[0]["logprob"])
top20 = sum(math.exp(t["logprob"]) for t in top)
among20 = alone / top20
# A top_p between the favourite's own bet and its bet recalculated among the 20 strongest:
# if top_k acts first and recalculates, the favourite alone passes it with top_k 20; without top_k, it does not.
between = round((alone + among20) / 2, 3)
print(f"The model {config.MODEL} bets:", ", ".join(f"{t['token']!r} {math.exp(t['logprob']):.1%}" for t in top[:5]))
print(f"The 20 strongest add up to {top20:.1%}; among them alone, {favourite!r} would be {among20:.1%}.")
print(f"Test top_p: {between} (between {alone:.1%} and {among20:.1%}).\n")

settings = [  # temperature, top_p, top_k
    (0.0, 1.0, 40),
    (2.0, 1.0, 40),           # no top_p: temperature 2 alone lets many pieces in
    (2.0, between, 20),       # top_k first: the favourite alone passes top_p
    (2.0, between, 1000),     # no top_k: the favourite needs the second bet next to it
    (2.0, min(alone, 0.5), 20),  # below the favourite's own bet: the favourite alone, whatever the order of top_k
]
for temperature, top_p, top_k in settings:
    drawn = collections.Counter(draw(temperature, top_p, top_k, seed)[0] for seed in range(DRAWS))
    common = ", ".join(f"{piece!r} {count}" for piece, count in drawn.most_common(4))
    print(f"temperature {temperature}, top_p {top_p}, top_k {top_k}: {len(drawn)} different pieces; {common}")
print(f"\nIf temperature acted before top_p, temperature 2 would let many pieces past every top_p above.")
