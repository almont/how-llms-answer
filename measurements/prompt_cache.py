"""At temperature 0, why does the same theme sometimes give a different text?

Writes "A day at Copacabana beach" at temperature 0 in four scenarios and counts the pieces:
the model just loaded, another theme just before, the same theme just before. Each text gets a short id: the
same id means the same text, also when both stop at the 600-piece limit. If loading mattered, only the
first call after a load would differ; if the prompt cache matters, the text depends on whether the same theme
ran just before. Then shows where the two texts split, with the bets on both sides.

Needs Ollama with the model (docker compose up -d). It unloads the model twice. About 2 minutes for llama3.2:3b.
Other models: TEXTGEN_MODEL=qwen3:4b uv run python measurements/prompt_cache.py. Nothing else may use Ollama meanwhile:
another request would take the cache.
Run: uv run python measurements/prompt_cache.py
Recorded 2026-12-29 (Ollama 0.40.15): from scratch 281 pieces, reused 299; split at the 28th piece; see CLAUDE.md.
Recorded 2026-12-30 with qwen3:4b: four different texts, depending on what ran before.
"""

import hashlib
import time

import httpx

from textgen import config
from textgen.generate import Result, first_split, generate

THEME = "A day at Copacabana beach"
OTHER = "A rainy morning in London"
UNLOAD = None
SCENARIOS = {
    "load, theme, theme": [UNLOAD, THEME, THEME],
    "load, other theme, theme": [UNLOAD, OTHER, THEME],
    "loaded: theme, other theme, theme": [THEME, OTHER, THEME],
    "theme, theme, theme": [THEME, THEME, THEME],
}


def unload() -> None:
    httpx.post(f"{config.OLLAMA_URL}/api/generate", json={"model": config.MODEL, "keep_alive": 0}, timeout=60)
    time.sleep(3)


def bets(result: Result, n: int) -> str:
    piece = result.pieces[n]
    return f"drew {piece.text!r}; bets " + ", ".join(f"{b.piece!r} {b.probability:.2%}" for b in piece.bets[:3])


for name, steps in SCENARIOS.items():
    print(name)
    for step in steps:
        if step is UNLOAD:
            unload()
            print("  (model unloaded)")
        else:
            result = generate(step, 0.0)
            text_id = hashlib.sha1(result.text.encode()).hexdigest()[:8]  # same id, same text
            print(f"  {step}: {len(result.pieces)} pieces, text {text_id}")

generate(OTHER, 0.0)
fresh = generate(THEME, 0.0)   # computed from scratch: another theme ran just before
cached = generate(THEME, 0.0)  # the same theme ran just before
split = first_split(fresh, cached)
print(f"\nFrom scratch {len(fresh.pieces)} pieces, reused {len(cached.pieces)}.")
if split is None:
    print("The two texts are identical this time.")
else:
    shared = "".join(p.text for p in fresh.pieces[max(0, split - 8):split])
    print(f"They split at piece {split + 1}, after {shared!r}:")
    print("  from scratch:", bets(fresh, split))
    print("  reused:      ", bets(cached, split))
