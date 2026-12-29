# CLAUDE.md

Study project: a theme becomes a short chronicle (English, three paragraphs) written by a local LLM, and the page shows every drawn piece with the model's bets. It goes with `explainers/how-an-llm-answers.md`, a one-page explanation of how an LLM produces text, from the typed text to the drawn token.

- The explainer's first draft, including the section "Inside this generator", was written by Claude at the user's request (2026-12-29), as an example; the user edits it from there. Later that day, at the user's request, Claude revised it to answer the tutor review's questions and to use the measured draw order and prompt-cache results. Do not rewrite its sections unless asked; when reviewing, point out vague, wrong or jargon-heavy passages and ask questions, and fix only English spelling and grammar, showing each change.
- The repository started as a copy of the from-prompt-to-token RAG (commit fbb2033). The RAG was removed on 2026-12-29 when the goal changed; it is in the git history.

## Code

- `src/textgen/generate.py`: `SYSTEM_PROMPT`, `request_body()` (every drawing rule is sent explicitly), `stream()` (yields each `Piece` with its bets, then `Finished`), `generate()` (with `on_piece` for live display), `first_split()` (first piece where two texts differ).
- `src/textgen/config.py`: model, default temperature, `TOP_BETS`, `MAX_PIECES`, `TOP_K`, `TOP_P`.
- `src/textgen/app.py`: Streamlit page with three tabs, Write, Compare and Inside the model (the model is loaded on a button press, once per server, with `st.cache_resource`); results are kept in `st.session_state` so widgets such as the filter toggle do not call the model again.
- `src/textgen/inside.py`: the "Inside the model" tab's engine. Loads the GGUF file Ollama runs with `transformers` on the CPU in bfloat16 (`load()`), and `Model.look()` returns the pieces with the start piece, the first coordinates, the last piece's attention per layer (mean over heads), the bets after each layer and the final bets; `neighbours()` and `similarity()` compare input coordinates. `missing()` says what is not installed. Heavy imports stay inside functions, so the rest runs without the `inside` group.
- `src/textgen/__main__.py`: command line.
- `measurements/`: scripts that reproduce the Learnings below (`draw_order.py`, `prompt_cache.py`, `first_piece.py`); not run by pytest.

## Commands (verified 2026-12-29)

- Service: `docker compose up -d` (Ollama on 127.0.0.1:11434). `compose.yaml` pins the project name `from-prompt-to-token` to reuse that project's Ollama volume, where the models are already pulled. That project's Postgres container and volume still exist; Compose may warn about an orphan container.
- Install: `uv sync --python 3.13`.
- Unit tests: `uv run pytest -q` (fake Ollama in `tests/conftest.py`, same line format as the real one).
- Integration tests: `uv run pytest -q -m integration` (about 30 s).
- Inside tab: `uv sync --python 3.13 --group inside` (CPU torch from the PyTorch CPU index), and the model file copied with the `docker cp` line in README (`inside.FETCH_COMMAND`). Tests: `uv run pytest -q -m inside` (about 2 minutes, loads the real model). Without the group, its unit tests are skipped (as in CI).
- Page: `uv run streamlit run src/textgen/app.py` (http://localhost:8501). Command: `uv run python -m textgen "<theme>" [--temperature T] [--inside]`.

## Learnings (Ollama 0.40.15, llama3.2:3b, GTX 1650 4 GB)

- Ollama has no tokenize endpoint. Pieces and bets come from `logprobs: true` with `top_logprobs` (up to 5 used here), in `/api/chat` and `/api/generate`, streamed or not. `prompt_eval_count` includes one start token ("the" counts 2).
- The bets are the model's own, before temperature: raw "The capital of France is" gives " Paris" about 61% at temperature 0, 0.5 and 1.5. Temperature, `top_k` and `top_p` only change the draw.
- Measured for the explainer: " Paris" 60.7%/61.2%, " located" 9.5%, then " not" and "..." swap around 3.7–3.9% between runs; " Hoth" is " H" + "oth". `llama3.2:3b`: 3,072 coordinates per piece, 28 layers, 128,256-piece vocabulary, 3.21 billion parameters (`/api/show`); `nomic-embed-text` returns 768 numbers.
- Context: Ollama loads `llama3.2:3b` with 4,096 pieces on this machine (`ollama ps`), although the model allows 131,072.
- Temperature 0 always draws the favourite, but the text depends on the prompt cache (measured 2026-12-29, 10 runs): when the prompt is computed from scratch (after loading, or after another theme) "A day at Copacabana beach" gives 281 pieces; when the same prompt ran just before and is reused from the cache, 299. Loading itself does not matter: a fresh model after another theme gives 281, a warm model after another theme gives 281 too. The texts split at the 28th piece (index 27, after "…as far as the eye can see."), a near-tie: " Beach" 19.41% vs " Women" 18.59% from scratch, 19.11% vs 19.29% cached. Repeated cached calls repeat exactly. The integration test runs once first so the compared calls are both cached.
- Order of the draw (Ollama 0.40.15, llamacpp runner; 80 draws per setting on raw "The capital of France is", " Paris" 60.7%, " located" 9.5%): first only the `top_k` strongest bets stay and their percentages are recalculated among them (the top 20 add up to 92.1%, so " Paris" becomes about 66%); then `top_p` keeps the smallest group of those recalculated percentages that reaches it; temperature acts last, only among what is left. Evidence: temperature 2 with top_p 0.62 and top_k 40 drew " Paris" 80/80; with top_k 1000 it drew " Paris" 57 and " located" 23 (29%; temperature 2 between the two predicts 28%); top_p 0.75 with top_k 40 let "..." in too. Without top_p, temperature 2 gave 28 different pieces.
- Comparing temperature 0 with 1.2 on "A day at Copacabana beach" (2 runs): the texts split at piece 3 (" beats" 45% vs " beat" 25%) and at piece 2 (" sun" 72% vs " sand" 5%), with identical bets on both sides at the split.
- The first answer after loading takes longer; after a reboot Ollama may fall back to CPU ("GPU discovery watchdog timed out"); `docker compose restart ollama` fixed it in the previous project.
- Inside the model (`transformers` 5.27, CPU, bfloat16, GGUF file from Ollama's volume): loading takes about 1.5 minutes and 9.6 GB of memory (float32 needed 13.4 GB). Without the start piece `<|begin_of_text|>` the bets drift (" Paris" 60.2%, " located" missing from the top 5); with it, " Paris" 61.9%, " located" 8.9%, "..." 3.7%, " not" 3.5%, close to Ollama.
- Bets after each layer, "The capital of France is": " Paris" is at 0% up to layer 17, " located" leads at layers 17–19 (54% at 18), " Paris" takes over at 20 (45%), peaks at 98% around layer 26, and the last two layers bring it back to 62%.
- In the last layer, the last piece " is" puts 74% of its attention on the start piece, 15% on itself and 6% on " France".
- First-piece attention, 10 sentences (English, Portuguese, code, "2 + 2 =", 6 to 17 pieces; layers 3–28, all heads, every later piece): 82% to 89% goes to the first piece. Without the start piece, the first word gets almost the same (80% to 88%): it is the position, not the piece. Weighted by the size of what each piece sends, the first piece still accounts for 45% to 62%. Zeroing what the start piece sends (its value vectors, in every layer) changed the favourite in 7 of 10 sentences (" Paris" 62% became " a" 36%); zeroing a word in the middle changed it in 2 of 10. The start piece only attends to itself, so what it sends is the same in every sentence: a fixed contribution the model relies on, not information about the sentence.
- Input coordinates: " planet"·" moon" 0.215, " planet"·" sandwich" 0.036 (cosine). The nearest pieces to " planet" are spellings (" Planet" 0.77, "planet", " planets"); " Earth" is 8th (0.36).
