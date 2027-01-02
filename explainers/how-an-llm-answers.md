# How an LLM answers: from the typed text to the drawn token

## Text becomes pieces

<!-- Guiding question: what happens to the typed text (a question, or a theme) before the model reads it? -->

The model never sees your sentence as letters or as whole words. First, a fixed dictionary cuts the text into pieces, called tokens. The dictionary was made before the model was trained, and it never changes: in `llama3.2:3b`, it has 128,256 pieces. A common word is usually one piece. A rare word or a name may be split into several: in `llama3.2:3b`, "Hoth" becomes two pieces, " H" + "oth" (the space before a word sticks to its first piece). Each piece in the dictionary has a number, so "Where is Hoth?" turns into a short list of numbers. From here on, the model works with that list of numbers, not with letters.

## Pieces become numbers

<!-- Guiding question: why does the model need coordinates instead of words? -->

A piece's number is just a label, like a locker number: locker 512 is not "close" to locker 513 in meaning. So each piece is swapped for a long list of coordinates: in `llama3.2:3b`, 3,072 of them, a point in a space with 3,072 directions. These coordinates were learned during training, when the model read a huge amount of text and its numbers were adjusted, again and again, to bet better on the next piece. Pieces used in similar ways end up near each other: "planet" lands near "moon", far from "sandwich". The model also needs the order, because "dog bites man" and "man bites dog" use the same pieces. In `llama3.2:3b`, the order is not added to the coordinates here; it comes in at the next step, when the pieces look at each other and take into account how far apart they are.

## Each piece looks at the others

<!-- Guiding question: how does the model understand an ambiguous word from its context? -->

A word like "bank" starts with the same coordinates whether you mean a river bank or a savings bank. Then, layer after layer (28 of them in `llama3.2:3b`), every piece looks back at the pieces before it and decides how much each one matters to it. It does this by matching: each piece turns its coordinates into a kind of question, each earlier piece turns its own into a kind of label, and the better a label matches the question, the more that piece counts. If "river" is nearby, "bank" pulls in some of its meaning and its coordinates shift toward the river sense. Each layer also has a second step, in which every piece goes through a calculation on its own coordinates, without looking at the others. In `llama3.2:3b`, the second step of the middle layers (13 to 20) matters most for facts: when it was removed, the bet on answers such as " Tokyo" fell to a fifth or a third, while answers copied from the sentence itself held up much better. Which layers matter most depends on the model: in `qwen3:4b`, the same test pointed to layers near the end (29 to 32 of 36). After many layers, each piece carries the meaning it has in this sentence, not just in the dictionary.

## The model bets on the next piece

<!-- Guiding question: what comes out of the last layer? -->

At the end of the last layer, the model takes the coordinates of the final piece, as the layers have changed them, and turns them into a score for every piece in its dictionary: how likely each one is to come next. The scores are turned into percentages that add up to 100%. After "The capital of France is", `llama3.2:3b` gives " Paris" about 61%, " located" about 10%, and spreads the rest over the other 128,000 or so pieces in its dictionary. The model does not write a sentence. It only produces this list of bets for one piece.

## Someone draws a ticket

<!-- Guiding question: why can the same question give different answers? -->

Next, one piece is picked from the list, like drawing a raffle ticket where likely pieces hold more tickets. The model does not do this: the program that runs it does (in this project, Ollama). The model only gives the bets. That is why the same question can give different answers: a different ticket early on sends the rest of the answer down another path. A setting called temperature changes the raffle. Low temperature gives even more tickets to the favourite, and high temperature spreads them out. At temperature 0 there is no raffle: the favourite always wins.

## Repeat until it stops

<!-- Guiding question: when does the answer end? -->

The drawn piece is added to the end of the text, and the process runs again to bet on the piece after it. The program keeps the work already done for the earlier pieces, so each step only computes the new piece, which still looks back at all of them. An answer is written one piece at a time, each step seeing everything written so far. It stops when the model draws a special "end" piece, or when it hits a limit: a maximum number of pieces, or the end of the space the model can read at once, called its context: 4,096 pieces, as Ollama loads `llama3.2:3b` on this machine.

## Inside this generator

<!-- Guiding question: where does each step above happen when you give this project a theme, and what can you see of it on the page? -->

When you type a theme, such as "A day at Copacabana beach", the project does not send it alone. It puts a few instructions in front: write a short chronicle, in English, in exactly three paragraphs (`generate.SYSTEM_PROMPT`). Instructions and theme travel together to Ollama, which runs `llama3.2:3b` on this machine (`generate.request_body`). Ollama cuts them into pieces; the project's own code never sees that cut.

Every step above happens inside Ollama, but the project asks to see the result of two of them. For each piece the model writes, Ollama also sends back the model's five strongest bets and its bet on the piece that was drawn (`"logprobs"` in `generate.request_body`). These are the model's own percentages: changing the temperature does not change them; it only changes the raffle. The raffle has two more fixed rules, written in `config.py`, and Ollama applies them in this order: first only the 40 strongest bets stay, their percentages recalculated among them; then only the smallest group of those that adds up to 90%. Temperature acts last, among what is left.

The page shows each piece as soon as it is drawn (`generate.stream`). When the raffle picks a piece that was not the strongest bet, that piece turns yellow, and hovering over any piece shows its bets (`app.highlighted`). At temperature 0.8, one chronicle about Copacabana had 340 pieces, and 70 of them were not the favourite. At temperature 0, none are.

The Compare tab writes the same theme twice, at two temperatures, side by side. As long as both raffles pick the same piece, the two texts are identical. The page finds the first piece where they differ (`generate.first_split`) and shows both sides' bets there, and the bets are the same: in one Copacabana run, after "The sun", both sides gave " beats" 45% and " beat" 25%; temperature 0 took " beats", temperature 1.2 took " beat". In another run, they split at the second piece: " sun" 72% against " sand" 5%, and temperature 1.2 drew the 5% ticket. From there, each side bets on what it has written so far, so the two texts go different ways.

The Inside the model tab goes where Ollama does not. It loads the same model file and runs it on this machine's processor (`inside.load`), so it can show the steps above for the beginning of a sentence (`inside.Model.look`). "The capital of France is" becomes six pieces: the five words plus a start piece that the model always expects. Each piece becomes 3,072 coordinates, and the tab lists the first eight. It can also compare words: the coordinates of " planet" point closer to " moon" (0.215, on a scale where 1 means the same direction) than to " sandwich" (0.036), but the closest pieces of all are other spellings of the same word, such as " Planet" (0.77).

For each of the 28 layers, the tab shows how the last piece, " is", shares its attention among the pieces up to itself. In the last layer, 74% goes to the start piece; " is" keeps 15% for itself, and " France" gets 6%. In ten different sentences, 82% to 89% of the attention went to the first piece, and to whatever piece came first when the start piece was left out. The start piece only sees itself, so it cannot tell the model anything about the sentence; still, the model relies on it: when what it sends was removed, the favourite changed in 7 of 10 sentences, against 2 of 10 for a word in the middle. The tab also asks what the model would bet if it stopped after each layer. Up to layer 17, " Paris" gets nothing, and " located" leads at layers 17 to 19. At layer 20, " Paris" takes over with 45%; it reaches 98% around layer 26, and the last two layers bring it down to 62%, close to the 61% that Ollama gives.

The text ends when the model draws its end piece, or when it reaches 600 pieces (`config.MAX_PIECES`), and the page says which. Three short paragraphs take about 300.

Temperature 0 does not promise exactly the same text every time. The favourite always wins, but which piece is the favourite can change with tiny differences in the numbers. Ollama keeps the work done on the last text it read, and when the same text comes again it reuses that work instead of computing it from scratch. The two ways give very slightly different numbers. In the Copacabana chronicle, the 28th piece was a near-tie: computed from scratch, " Beach" 19.4% against " Women" 18.6%; reused, " Women" 19.3% against " Beach" 19.1%. From there the two texts went different ways, to 281 pieces and 299. Runs that reuse the work repeat each other exactly.

<!--
Where to look in the code (src/textgen/):

The text the model reads
- generate.py, SYSTEM_PROMPT: the instructions sent with every theme (short chronicle, English, three paragraphs).
- generate.py, request_body(): the system prompt plus the theme as the user message. Where do the pieces of "Text becomes pieces" come from here? (Ollama cuts them; the code never sees the cut.)

The bets and the draw
- generate.py, request_body(): "logprobs": True and "top_logprobs": config.TOP_BETS (5) ask Ollama for the model's bets on every piece.
- config.py: MODEL = "llama3.2:3b", TEMPERATURE = 0.8 (default), TOP_K = 40, TOP_P = 0.9. Which of these change the bets, and which only change the draw? (Measured: the bets do not change with temperature; the draw applies TOP_K, then TOP_P, then temperature; see CLAUDE.md.)
- generate.py, Piece.favourite and Result.surprises: when did the draw not pick the strongest bet?
- app.py, highlighted(): the pieces on yellow on the page.

Repeat until it stops
- generate.py, stream(): one Piece per drawn piece, then Finished with Ollama's done_reason.
- config.py, MAX_PIECES = 600, sent as num_predict: "stop" means the model drew its end piece, "length" means it hit this limit.
- Ollama's context on this machine: 4,096 pieces (ollama ps).

Two temperatures, side by side
- generate.py, first_split(): the first piece where two texts differ. Why are the bets at that piece the same on both sides?
- app.py, the Compare tab; or the command line: python -m textgen "<theme>" --temperature 0 --versus 1.2.

Inside the model (optional: uv sync --group inside, and the model file; see README)
- inside.py, load(): the same GGUF file Ollama runs, loaded with transformers on the CPU (bfloat16). Why does Ollama not show these steps?
- inside.py, Model.look(): the pieces with the start piece, the first coordinates, the last piece's attention per layer, and the bets after each layer. Why do the bets drift when the start piece is left out?
- inside.py, Model.neighbours() and similarity(): which pieces have nearby coordinates.
- app.py, the "Inside the model" tab.

Same theme, same text?
- At temperature 0, Result.surprises is always 0. Is the text then always the same? (See CLAUDE.md: a prompt computed from scratch and the same prompt reused from Ollama's cache flipped a near-tie at the 28th piece.)
- tests/test_end_to_end.py: what does the integration test check, and why does it warm up first?
-->
