"""With the real model. Needs `docker compose up -d` and llama3.2:3b pulled."""

import pytest

from textgen import generate

pytestmark = pytest.mark.integration
THEME = "A day at Copacabana beach"


def test_at_temperature_zero_every_piece_is_the_favourite_and_the_text_repeats():
    # A prompt computed from scratch and the same prompt reused from Ollama's cache give slightly different
    # numbers, and a near-tie flips (" Beach" 19.41% vs " Women" 18.59%, then 19.11% vs 19.29%). Run once
    # first, so both compared calls reuse the cache.
    generate.generate(THEME, temperature=0)
    first = generate.generate(THEME, temperature=0)
    second = generate.generate(THEME, temperature=0)
    assert first.text.strip() and first.reason in ("stop", "length")
    assert first.surprises == 0
    assert first.text == second.text


def test_every_piece_comes_with_bets_that_include_the_favourite_first():
    result = generate.generate(THEME, temperature=1.0)
    assert result.pieces and all(p.bets for p in result.pieces)
    assert all(p.bets[0].probability >= p.bets[-1].probability for p in result.pieces)
