# How an LLM answers: from the typed text to the drawn token

## Text becomes pieces

<!-- Guiding question: what happens to the question before the model reads it? -->

## Pieces become numbers

<!-- Guiding question: why does the model need coordinates instead of words? -->

## Each piece looks at the others

<!-- Guiding question: how does the model understand an ambiguous word from its context? -->

## The model bets on the next piece

<!-- Guiding question: what comes out of the last layer? -->

## Someone draws a ticket

<!-- Guiding question: why can the same question give different answers? -->

## Repeat until it stops

<!-- Guiding question: when does the answer end? -->

## Inside this RAG

<!-- Guiding question: where do the retrieved excerpts enter this path, and what does that change? -->

<!--
Where to look in the code (src/rag/):

Search: where the excerpts are found
- pipeline.py, answer(): picks the search mode (config.SEARCH_MODE, default "hybrid") and keeps the first config.TOP_K results (5).
- store.py, search_dense(): embedding search, limit 20. Which model turns the question into numbers? (ollama.py, embed(); config.EMBED_MODEL = "nomic-embed-text")
- store.py, search_lexical(): keyword search, limit 20.
- search.py, rrf(): fuses the two rankings.
- search.py, passes_threshold(): minimum similarity (config.MIN_SIMILARITY = 0.55); below it, no model call at all.
- rewrite.py, rewrite_question(): precise mode only, rewrites the question before searching (config.REWRITE_MODEL).

Excerpts in the prompt: where the excerpts become part of the text the model reads
- pipeline.py, SYSTEM_PROMPT: the instructions sent with every question.
- pipeline.py, build_answer_message(): lays out the excerpts as "[n]", "Source: <heading path>", text, then the question.
- pipeline.py, finish(): calls generate(SYSTEM_PROMPT, build_answer_message(...)).
- grounding.py, keep_cited() and judge(): what happens to the answer after generation? Do they change how tokens are drawn?

Generation parameters
- config.py: ANSWER_MODEL = "llama3.2:3b" (fast), PRECISE_MODEL = "qwen3:4b" (precise), JUDGE_MODEL = "qwen3:4b".
- ollama.py, chat(): options {"temperature": 0}; "shift": False; "think" only when given.
- Token limit: no num_predict is set anywhere. What stops the answer, then? Candidates to check: the end-of-answer token, SYSTEM_PROMPT's "at most three sentences", Ollama's default context of 4,096 tokens with shift False.
- llamaindex_flow.py, _llm(): temperature=0, context_window=CONTEXT_WINDOW (4096) in the comparison flow.
- With temperature 0, does "someone draws a ticket" still happen here? (See CLAUDE.md, "Runs are deterministic", and its exception n08.)
-->
