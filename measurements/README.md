# Measurements

Scripts that produce the numbers quoted in `explainers/how-an-llm-answers.md` and recorded in `CLAUDE.md`. Run them again after changing Ollama, the model or the machine, and compare with the recorded results.

| Script | Question | Needs | Time | Recorded result (2026-12-29) |
|---|---|---|---|---|
| `draw_order.py` | In which order does Ollama apply top_k, top_p and temperature? | Ollama | ~2 min | top_k first (bets recalculated among the 40), then top_p, then temperature |
| `prompt_cache.py` | Why can temperature 0 give two different texts? | Ollama (unloads the model) | ~2 min | from scratch 281 pieces, reused from the cache 299; split at the 28th piece |
| `first_piece.py` | How much attention goes to the first piece, and does the model need what the start piece sends? | `inside` group and model file | ~3 min, 10 GB | 82%–89% to the first piece; zeroing the start piece changed the favourite in 7 of 10 sentences, a middle word in 2 of 10 |

```sh
uv run python measurements/draw_order.py
uv run python measurements/prompt_cache.py
uv run python measurements/first_piece.py
```

Ollama must be running (`docker compose up -d`). For `first_piece.py`, install the `inside` group and copy the model file (see the main README); stop the page first if the Inside tab has the model loaded, or the machine may run short of memory.
