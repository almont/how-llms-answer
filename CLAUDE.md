# CLAUDE.md

Study project: a theme becomes a short chronicle (English, three paragraphs) written by a local LLM, and the page shows every drawn piece with the model's bets. It goes with `explainers/how-an-llm-answers.md`, a one-page explanation of how an LLM produces text, from the typed text to the drawn token.

- The explainer's first draft, including the section "Inside this generator", was written by Claude at the user's request (2026-12-29), as an example; the user edits it from there. Do not rewrite its sections unless asked; when reviewing, point out vague, wrong or jargon-heavy passages and ask questions, and fix only English spelling and grammar, showing each change.
- The repository started as a copy of the from-prompt-to-token RAG (commit fbb2033). The RAG was removed on 2026-12-29 when the goal changed; it is in the git history.

## Code

- `src/textgen/generate.py`: `SYSTEM_PROMPT`, `request_body()` (every drawing rule is sent explicitly), `stream()` (yields each `Piece` with its bets, then `Finished`), `generate()` (with `on_piece` for live display), `first_split()` (first piece where two texts differ).
- `src/textgen/config.py`: model, default temperature, `TOP_BETS`, `MAX_PIECES`, `TOP_K`, `TOP_P`.
- `src/textgen/app.py`: Streamlit page with two tabs, Write and Compare; results are kept in `st.session_state` so widgets such as the filter toggle do not call the model again.
- `src/textgen/__main__.py`: command line.

## Commands (verified 2026-12-29)

- Service: `docker compose up -d` (Ollama on 127.0.0.1:11434). `compose.yaml` pins the project name `from-prompt-to-token` to reuse that project's Ollama volume, where the models are already pulled. That project's Postgres container and volume still exist; Compose may warn about an orphan container.
- Install: `uv sync --python 3.13`.
- Unit tests: `uv run pytest -q` (fake Ollama in `tests/conftest.py`, same line format as the real one).
- Integration tests: `uv run pytest -q -m integration` (about 30 s).
- Page: `uv run streamlit run src/textgen/app.py` (http://localhost:8501). Command: `uv run python -m textgen "<theme>" [--temperature T] [--inside]`.

## Learnings (Ollama 0.40.15, llama3.2:3b, GTX 1650 4 GB)

- Ollama has no tokenize endpoint. Pieces and bets come from `logprobs: true` with `top_logprobs` (up to 5 used here), in `/api/chat` and `/api/generate`, streamed or not. `prompt_eval_count` includes one start token ("the" counts 2).
- The bets are the model's own, before temperature: raw "The capital of France is" gives " Paris" about 61% at temperature 0, 0.5 and 1.5. Temperature, `top_k` and `top_p` only change the draw.
- Measured for the explainer: " Paris" 60.7%/61.2%, " located" 9.5%, then " not" and "..." swap around 3.7–3.9% between runs; " Hoth" is " H" + "oth". `llama3.2:3b`: 3,072 coordinates per piece, 28 layers, 128,256-piece vocabulary, 3.21 billion parameters (`/api/show`); `nomic-embed-text` returns 768 numbers.
- Context: Ollama loads `llama3.2:3b` with 4,096 pieces on this machine (`ollama ps`), although the model allows 131,072.
- Temperature 0 always draws the favourite, but the text is not always identical: the first call after the model loads gave a different text from later calls, in two load cycles (281 vs 299 pieces for "A day at Copacabana beach"). At piece 27 the numbers differed slightly and a near-tie flipped (" Beach" 19.41% vs " Women" 18.59% on the first call; 19.11% vs 19.29% later). Later calls repeat exactly. Cause not tested (possibly reuse of the cached prompt). The integration test warms up first.
- Comparing temperature 0 with 1.2 on "A day at Copacabana beach" (2 runs): the texts split at piece 3 (" beats" 45% vs " beat" 25%) and at piece 2 (" sun" 72% vs " sand" 5%), with identical bets on both sides at the split.
- The first answer after loading takes longer; after a reboot Ollama may fall back to CPU ("GPU discovery watchdog timed out"); `docker compose restart ollama` fixed it in the previous project.
