"""In which order does Ollama apply top_k, top_p and temperature?

Draws one piece after the raw text "The capital of France is", 80 times per setting (seeds 0-79), and counts
which pieces come out. The model bets about 61% on " Paris" and 9.5% on " located".

- If temperature acted before top_p, temperature 2 would flatten the bets and let many pieces past any top_p.
- If top_p were taken on the model's original percentages, top_p 0.62 would need " located" next to " Paris".
- If top_k comes first and recalculates the percentages among the pieces it keeps, " Paris" alone passes 62%.

Needs Ollama with the model (docker compose up -d). About 2 minutes.
Run: uv run python measurements/draw_order.py
Recorded 2026-12-29 (Ollama 0.40.15): top_k, then top_p on the recalculated bets, then temperature; see CLAUDE.md.
"""

import collections
import math

import httpx

from textgen import config

TEXT = "The capital of France is"
DRAWS = 80
SETTINGS = [  # temperature, top_p, top_k
    (0.0, 1.0, 40),
    (2.0, 1.0, 40),
    (2.0, 0.62, 40),
    (2.0, 0.5, 40),
    (2.0, 0.62, 1000),
    (2.0, 0.62, 10),
    (2.0, 0.70, 40),
    (2.0, 0.75, 40),
]

client = httpx.Client(base_url=config.OLLAMA_URL, timeout=300)


def draw(temperature: float, top_p: float, top_k: int, seed: int, bets: int = 5) -> tuple[str, list[dict]]:
    answer = client.post("/api/generate", json={
        "model": config.MODEL, "prompt": TEXT, "raw": True, "stream": False,
        "logprobs": True, "top_logprobs": bets,  # Ollama accepts at most 20
        "options": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "num_predict": 1, "seed": seed},
    }).raise_for_status().json()
    return answer["response"], answer["logprobs"][0]["top_logprobs"]


_, top = draw(0.0, 1.0, 40, 0, bets=20)
print("The model's bets:", ", ".join(f"{t['token']!r} {math.exp(t['logprob']):.1%}" for t in top[:5]))
top20 = sum(math.exp(t["logprob"]) for t in top)
paris = math.exp(top[0]["logprob"])
print(f"The 20 strongest add up to {top20:.1%}; among them alone, {top[0]['token']!r} would be {paris / top20:.1%}.\n")

for temperature, top_p, top_k in SETTINGS:
    drawn = collections.Counter(draw(temperature, top_p, top_k, seed)[0] for seed in range(DRAWS))
    common = ", ".join(f"{piece!r} {count}" for piece, count in drawn.most_common(4))
    print(f"temperature {temperature}, top_p {top_p}, top_k {top_k}: {len(drawn)} different pieces; {common}")
