# how-llms-answer

Give a theme, such as "A day at Copacabana beach", and a local LLM writes a short chronicle about it in English, in three paragraphs. The page shows what happens inside: every piece the model drew, its bets for each piece, and where the draw did not pick the favourite.

The **Compare** tab writes the same theme at two temperatures, side by side, and shows where the two texts split: up to that piece both read the same text and had the same bets, so the difference comes only from the draw.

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

Ollama listens on `127.0.0.1:11434`. Override with `TEXTGEN_OLLAMA_URL`; change the model with `TEXTGEN_MODEL`.

## What the numbers mean

- **Bets** are the model's own percentages for the next piece (Ollama `logprobs`). Temperature does not change them.
- **Temperature** changes the draw: at 0 the favourite always wins; higher values let weaker bets win more often. The draw also keeps only the 40 strongest bets and, among them, the smallest group that holds 90% (`top_k` 40, `top_p` 0.9, Ollama's defaults, set in `src/textgen/config.py`).
- **Stopped because**: the model drew its end piece, or it reached the limit of 600 pieces.

## Tests

```sh
uv run pytest -q                 # unit tests, with a fake Ollama (also in CI)
uv run pytest -q -m integration  # with the real model; needs the service and llama3.2:3b
```

## History

This repository started from the local RAG of the project from-prompt-to-token. The RAG was removed when the goal became writing from a theme; it is still in this repository's git history.
