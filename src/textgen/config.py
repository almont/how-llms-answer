"""Settings, overridable with environment variables."""

import os

OLLAMA_URL = os.getenv("TEXTGEN_OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("TEXTGEN_MODEL", "llama3.2:3b")
TEMPERATURE = 0.8  # default of the page and the command; 0 always draws the favourite
TOP_BETS = 5  # bets shown for each piece
MAX_PIECES = 600  # safety limit; three short paragraphs take about 250
# The draw only considers the 40 favourites (their bets recalculated among them), then the smallest group of
# those that holds 90%; temperature acts last, among what is left (measured; see CLAUDE.md).
# These are Ollama's defaults, written here so the page can show them and they cannot change unseen.
TOP_K = 40
TOP_P = 0.9
