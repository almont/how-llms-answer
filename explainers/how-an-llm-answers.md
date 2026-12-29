# How an LLM answers: from the typed text to the drawn token

## Text becomes pieces

<!-- Guiding question: what happens to the question before the model reads it? -->

The model never sees your sentence as letters or as whole words. First, a fixed dictionary cuts the text into pieces, called tokens. A common word is usually one piece. A rare word or a name may be split into several: in `llama3.2:3b`, "Hoth" becomes two pieces, " H" + "oth" (the space before a word sticks to its first piece). Each piece in the dictionary has a number, so "Where is Hoth?" turns into a short list of numbers. The model only ever works with that list.

## Pieces become numbers

<!-- Guiding question: why does the model need coordinates instead of words? -->

A piece's number is just a label, like a locker number: locker 512 is not "close" to locker 513 in meaning. So each piece is swapped for a long list of coordinates: in `llama3.2:3b`, 3,072 of them, a point in a space with 3,072 directions. These coordinates were learned during training, so pieces used in similar ways end up near each other: "planet" lands near "moon", far from "sandwich". The position of each piece in the sentence is also mixed in, because "dog bites man" and "man bites dog" use the same pieces.

## Each piece looks at the others

<!-- Guiding question: how does the model understand an ambiguous word from its context? -->

A word like "bank" starts with the same coordinates whether you mean a river bank or a savings bank. Then, layer after layer (28 of them in `llama3.2:3b`), every piece looks back at the pieces before it and decides how much each one matters to it. If "river" is nearby, "bank" pulls in some of its meaning and its coordinates shift toward the river sense. After many layers, each piece carries the meaning it has in this sentence, not just in the dictionary.

## The model bets on the next piece

<!-- Guiding question: what comes out of the last layer? -->

At the end of the last layer, the model looks at the final piece and gives a score to every piece in its dictionary: how likely each one is to come next. The scores are turned into percentages that add up to 100%. After "The capital of France is", `llama3.2:3b` gives " Paris" about 61%, " located" about 10%, and spreads the rest over the other 128,000 or so pieces in its dictionary. The model does not write a sentence. It only produces this list of bets for one piece.

## Someone draws a ticket

<!-- Guiding question: why can the same question give different answers? -->

Next, one piece is picked from the list, like drawing a raffle ticket where likely pieces hold more tickets. That is why the same question can give different answers: a different ticket early on sends the rest of the answer down another path. A setting called temperature changes the raffle. Low temperature gives even more tickets to the favourite, and high temperature spreads them out. At temperature 0 there is no raffle: the favourite always wins.

## Repeat until it stops

<!-- Guiding question: when does the answer end? -->

The drawn piece is added to the end of the text, and the whole process runs again to bet on the piece after it. An answer is written one piece at a time, each step seeing everything written so far. It stops when the model draws a special "end" piece, or when it hits a limit: a maximum number of pieces, or the end of the space the model can read at once.

## Inside this RAG

<!-- Guiding question: where do the retrieved excerpts enter this path, and what does that change? -->

This project adds a step before the model reads anything: it searches 104 Wikipedia-style articles for the passages most related to the question. Two searches run side by side. One compares meaning, using a separate small model (`nomic-embed-text`) that turns the question and every passage into coordinates: 768 of them, fewer than the answer model's 3,072, in a space of its own. The other matches keywords. Their results are merged and the top 5 passages are kept (`pipeline.answer`, `store.search_dense`, `store.search_lexical`, `search.rrf`). If even the best passage is not close enough in meaning, the model is not called at all, and the system says it could not find the answer (`search.passes_threshold`).

The passages do not go into the model through a special door. They are pasted into the text as numbered excerpts, followed by the question and a few rules, such as "use only the excerpts" and "cite [1], [2]" (`pipeline.SYSTEM_PROMPT`, `pipeline.build_answer_message`). For the model, they are just more pieces to look at. That is what changes the bets: when " Kepler-16b" is in the excerpts, the pieces of the answer can look at it, and it becomes a likely next piece.

Generation runs at temperature 0 (`ollama.chat`), so the favourite piece always wins, and the same question with the same excerpts gives the same answer. The code sets no maximum number of pieces. The answer ends when the model draws its end piece, helped by the rule "at most three sentences", or when it fills the 4,096 pieces Ollama lets it read and write. After the answer is written, two checks run that do not change how pieces are drawn: sentences without a citation are removed (`grounding.keep_cited`), and a second model judges whether the excerpts support the answer (`grounding.judge`).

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
