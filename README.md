# how-llms-answer

Give a theme, such as "A day at Copacabana beach", and a local LLM writes a short chronicle about it in English, in three paragraphs. The page shows what happens inside: every piece the model drew, its bets for each piece, and where the draw did not pick the favourite.

The **Compare** tab writes the same theme at two temperatures, side by side, and shows where the two texts split: up to that piece both read the same text and had the same bets, so the difference comes only from the draw.

The **Inside the model** tab goes where Ollama does not: it runs the same `llama3.2:3b` weights itself, on the CPU, and shows a sentence's pieces and their numbers, the first coordinates of each piece, where the last piece looks in each layer, what the model would bet after each of its 28 layers, how the bets change when a step is switched off in some layers (the second step, the looking step, or what the start piece sends), and which words have nearby coordinates. It is optional (see below).

Everything runs on one machine: Ollama in Docker with `llama3.2:3b`, and the Python app directly on the host.

## How an LLM answers

[explainers/how-an-llm-answers.md](explainers/how-an-llm-answers.md): from the typed text to the drawn token, step by step, without jargon. The generator is the hands-on version of that page.

## Run it

Requirements: Docker with NVIDIA GPU access, [uv](https://docs.astral.sh/uv/).

```sh
docker compose up -d
docker compose exec ollama ollama pull llama3.2:3b
uv sync --python 3.13

uv run streamlit run src/textgen/app.py    # page on http://localhost:8501
uv run python -m textgen "A day at Copacabana beach" [--temperature 0.8] [--inside] [--versus 1.2]
```

`--inside` lists every piece with the model's five strongest bets; `*` marks a piece the draw took although it was not the favourite. `--versus T` also writes at temperature T and shows where the two texts split, with each side's bets at that piece.

For the **Inside the model** tab (optional; about 1 GB of packages, and 9 GB of memory while the model is loaded):

```sh
uv sync --python 3.13 --group inside
mkdir -p ~/.cache/textgen && docker cp from-prompt-to-token-ollama-1:/root/.ollama/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff ~/.cache/textgen/llama3.2-3b.gguf
```

The second line copies the model file Ollama runs (1.9 GB) out of its volume; `TEXTGEN_MODEL_FILE` points elsewhere. Without these, the tab says what is missing and the rest of the page works as before.

Ollama listens on `127.0.0.1:11434`. Override with `TEXTGEN_OLLAMA_URL`; change the model with `TEXTGEN_MODEL`.

## What the numbers mean

- **Bets** are the model's own percentages for the next piece (Ollama `logprobs`). Temperature does not change them.
- **Temperature** changes the draw: at 0 the favourite always wins; higher values let weaker bets win more often. The draw also keeps only the 40 strongest bets and, among them, the smallest group that holds 90% (`top_k` 40, `top_p` 0.9, Ollama's defaults, set in `src/textgen/config.py`). Measured order: the 40 are kept first and their bets recalculated among them, then the 90% cut is made on those, and temperature acts last, among what is left.
- **Same theme at temperature 0**: the text repeats when Ollama reuses the prompt from its cache (the same theme ran just before). Computed from scratch, the numbers come out slightly different and a near-tie can flip, so the first text can differ.
- **Stopped because**: the model drew its end piece, or it reached the limit of 600 pieces.

## Tests

```sh
uv run pytest -q                 # unit tests, with a fake Ollama (also in CI)
uv run pytest -q -m integration  # with the real model; needs the service and llama3.2:3b
uv run pytest -q -m inside       # the Inside tab's model run here; needs the inside group and the model file
```

The unit tests for the Inside tab use a tiny random model and are skipped when the `inside` group is not installed (as in CI).

## Measurements

[measurements/](measurements/): the scripts behind the numbers in the explainer (order of the draw, the prompt cache at temperature 0, attention to the first piece), with the results recorded on this machine.

## History

This repository started from the local RAG of the project from-prompt-to-token. The RAG was removed when the goal became writing from a theme; it is still in this repository's git history.
