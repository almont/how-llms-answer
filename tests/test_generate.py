"""What the generator asks the model for, and how it reads the drawn pieces and their bets."""

import httpx
import pytest

from textgen import config, generate


def test_the_text_is_the_drawn_pieces_in_order(ollama):
    result = generate.generate("A day at Copacabana beach")
    assert result.text == "The sea hums"
    assert [p.text for p in result.pieces] == ["The", " sea", " hums"]


def test_each_piece_keeps_its_bet_and_the_strongest_bets_first(ollama):
    hums = generate.generate("theme").pieces[2]
    assert hums.probability == pytest.approx(0.2)
    assert [(b.piece, round(b.probability, 3)) for b in hums.bets] == [(" is", 0.7), (" hums", 0.2), (" was", 0.1)]


def test_a_piece_that_was_not_the_strongest_bet_is_counted_as_a_surprise(ollama):
    result = generate.generate("theme")
    assert [p.favourite for p in result.pieces] == [True, True, False]
    assert result.surprises == 1


def test_the_reason_it_stopped_is_reported(ollama):
    assert generate.generate("theme").reason == "stop"
    ollama.state["reason"] = "length"
    assert generate.generate("theme").reason == "length"


def test_the_request_asks_for_bets_and_sets_every_drawing_rule(ollama):
    generate.generate("  A day at Copacabana beach  ", temperature=0.3)
    body = ollama.sent[0]
    assert body["model"] == config.MODEL
    assert body["messages"][0] == {"role": "system", "content": generate.SYSTEM_PROMPT}
    assert body["messages"][1] == {"role": "user", "content": "A day at Copacabana beach"}
    assert body["stream"] is True and body["logprobs"] is True and body["top_logprobs"] == config.TOP_BETS
    assert body["options"] == {"temperature": 0.3, "top_k": config.TOP_K, "top_p": config.TOP_P,
                               "num_predict": config.MAX_PIECES}


def test_the_prompt_asks_for_a_three_paragraph_chronicle_in_english():
    assert "three paragraphs" in generate.SYSTEM_PROMPT and "English" in generate.SYSTEM_PROMPT


def test_an_empty_theme_is_refused_before_calling_the_model(ollama):
    with pytest.raises(ValueError):
        generate.generate("   ")
    assert ollama.sent == []


def test_an_error_from_the_model_server_is_raised(monkeypatch):
    def handler(request):
        return httpx.Response(200, content=b'{"error": "model not found"}')

    monkeypatch.setattr(generate, "_client", httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)))
    with pytest.raises(RuntimeError, match="model not found"):
        generate.generate("theme")


def test_each_piece_is_handed_over_as_soon_as_it_is_drawn(ollama):
    seen = []
    generate.generate("theme", on_piece=lambda p: seen.append(p.text))
    assert seen == ["The", " sea", " hums"]


def _result(*pieces: str) -> generate.Result:
    return generate.Result("".join(pieces), [generate.Piece(p, 1.0, []) for p in pieces])


@pytest.mark.parametrize(("a", "b", "split"), [
    (("The", " sea", " hums"), ("The", " sea", " hums"), None),   # identical
    (("The", " sea", " hums"), ("The", " sea", " is"), 2),        # third piece differs
    (("A",), ("The",), 0),                                          # differ from the start
    (("The", " sea"), ("The", " sea", " hums"), 2),               # one stops earlier
])
def test_first_split_is_the_first_piece_where_the_texts_differ(a, b, split):
    assert generate.first_split(_result(*a), _result(*b)) == split
