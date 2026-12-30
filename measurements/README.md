# Measurements

Scripts that produce the numbers quoted in `explainers/how-an-llm-answers.md` and recorded in `CLAUDE.md`. Run them again after changing Ollama, the model or the machine, and compare with the recorded results.

| Script | Question | Needs | Time | Recorded result (llama3.2:3b, 2026-12-29) |
|---|---|---|---|---|
| `draw_order.py` | In which order does Ollama apply top_k, top_p and temperature? | Ollama | ~2 min | top_k first (bets recalculated among the 40), then top_p, then temperature |
| `prompt_cache.py` | Why can temperature 0 give two different texts? | Ollama (unloads the model) | ~2 min | from scratch 281 pieces, reused from the cache 299; split at the 28th piece |
| `second_step.py` | Is much of what the model knows stored in each layer's second step? | `inside` group and model file | several minutes, 10 GB | in layers 13–20, zeroing the second step leaves 19%–30% of the bet on facts but 63%–76% on copies; zeroing the looking step there leaves facts almost intact (68%–98%). Layers 1–4 break everything either way |
| `first_piece.py` | How much attention goes to the first piece, and does the model need what the start piece sends? | `inside` group and model file | ~3 min, 10 GB | 82%–89% to the first piece; zeroing the start piece changed the favourite in 7 of 10 sentences, a middle word in 2 of 10 |

```sh
uv run python measurements/draw_order.py
uv run python measurements/prompt_cache.py
uv run python measurements/first_piece.py
uv run python measurements/second_step.py
```

Ollama must be running (`docker compose up -d`). For `first_piece.py` and `second_step.py`, install the `inside` group and copy the model file (see the main README); stop the page first if the Inside tab has the model loaded, or the machine may run short of memory.

## The same measurements with qwen3:4b (2026-12-30)

| Script | llama3.2:3b | qwen3:4b |
|---|---|---|
| `draw_order.py` | top_k, then top_p, then temperature | the same: the draw is done by Ollama, not by the model |
| `prompt_cache.py` | two texts: from scratch, or reused from the cache | four texts, depending on what ran before |
| `first_piece.py`, attention | 82%–89% on the first piece (a start piece) | 70%–84% on the first piece (the first word: this model adds no start piece) |
| `first_piece.py`, favourite changed | first piece zeroed 7/10, middle word 2/10 | 7/10 and 2/10 |
| `second_step.py`, where facts lean on the second step | layers 13–20 of 28 | layers 29–32 of 36 (11% of the bet left on facts, 95% on copies) |

qwen3:4b reasons before it answers, so `prompt_cache.py` compares pieces of reasoning, not of a chronicle.

To run them with qwen3:4b, pull the model, copy its file out of Ollama's volume (2.4 GB) and name it:

```sh
docker compose exec ollama ollama pull qwen3:4b
docker cp from-prompt-to-token-ollama-1:/root/.ollama/models/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f ~/.cache/textgen/qwen3-4b.gguf

TEXTGEN_MODEL=qwen3:4b uv run python measurements/draw_order.py
TEXTGEN_MODEL=qwen3:4b uv run python measurements/prompt_cache.py
TEXTGEN_MODEL_FILE=~/.cache/textgen/qwen3-4b.gguf uv run python measurements/first_piece.py
TEXTGEN_MODEL_FILE=~/.cache/textgen/qwen3-4b.gguf uv run python measurements/second_step.py
```
