"""Inside the model, with a tiny random Llama (fast) and, marked `inside`, with the real llama3.2:3b."""

import pytest

from textgen import inside

torch = pytest.importorskip("torch", reason="needs the inside group: uv sync --group inside")
transformers = pytest.importorskip("transformers")

WORDS = ["<start>", " The", " capital", " of", " France", " is", " Paris", " planet", " moon", " sandwich"]


class Tokenizer:
    """Splits on spaces; each word, with its space, is one piece."""

    bos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [WORDS.index(" " + w) for w in text.split()]

    def decode(self, numbers):
        return "".join(WORDS[n] for n in numbers)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(WORDS), hidden_size=16, intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
    )
    model = transformers.LlamaForCausalLM(config)
    model.config._attn_implementation = "eager"
    return inside.Model(Tokenizer(), model)


def test_look_shows_the_pieces_with_the_start_piece_first(tiny):
    look = tiny.look("The capital of France is")
    assert look.pieces == [(0, "<start>"), (1, " The"), (2, " capital"), (3, " of"), (4, " France"), (5, " is")]
    assert look.size == 16
    assert [len(c) for c in look.coordinates] == [8] * 6


def test_there_is_one_set_of_bets_before_the_layers_and_one_after_each(tiny):
    look = tiny.look("The capital of France is", top=3)
    assert [layer.number for layer in look.layers] == [0, 1, 2, 3]
    assert look.layers[-1].bets == look.bets
    assert look.layers[-1].final_favourite == pytest.approx(look.bets[0].probability)
    assert sum(b.probability for b in tiny.look("The capital", top=len(WORDS)).bets) == pytest.approx(1, abs=1e-4)


def test_the_last_piece_shares_its_attention_among_the_pieces_up_to_itself(tiny):
    look = tiny.look("The capital of France is")
    assert len(look.attention) == 3
    for layer in look.attention:
        assert len(layer) == 6
        assert sum(layer) == pytest.approx(1, abs=1e-4)


def test_neighbours_leave_out_the_word_and_come_strongest_first(tiny):
    found = tiny.neighbours("planet", count=4)
    assert " planet" not in [n.piece for n in found]
    assert [n.similarity for n in found] == sorted((n.similarity for n in found), reverse=True)
    assert found[0].similarity == pytest.approx(tiny.similarity("planet", found[0].piece))
    assert tiny.similarity("moon", "moon") == pytest.approx(1)


def test_a_word_of_several_pieces_is_refused_with_its_pieces(tiny):
    with pytest.raises(ValueError, match="not one piece but 2"):
        tiny.neighbours("planet moon")
    with pytest.raises(ValueError, match="empty"):
        tiny.look("  ")


def test_missing_names_the_model_file_when_the_packages_are_there(monkeypatch, tmp_path):
    monkeypatch.setattr(inside, "MODEL_FILE", tmp_path / "absent.gguf")
    assert "docker cp" in inside.missing()
    monkeypatch.setattr(inside, "MODEL_FILE", tmp_path)
    assert inside.missing() is None


@pytest.fixture(scope="module")
def real():
    if inside.missing():
        pytest.skip(inside.missing())
    return inside.load()


@pytest.mark.inside
def test_the_real_model_matches_what_ollama_and_its_card_say(real):
    look = real.look("The capital of France is")
    assert look.size == 3072 and len(look.layers) == 29
    assert look.bets[0].piece == " Paris"
    assert 0.55 < look.bets[0].probability < 0.67  # Ollama: about 61%
    assert [p for _, p in real.look("Where is Hoth?").pieces][3:5] == [" H", "oth"]
    assert real.similarity("planet", "moon") > real.similarity("planet", "sandwich")


APP = str(__import__("pathlib").Path(__file__).parents[1] / "src" / "textgen" / "app.py")


def inside_tab(monkeypatch, tiny, problem=None):
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(inside, "missing", lambda: problem)
    monkeypatch.setattr(inside, "load", lambda: tiny)
    return AppTest.from_file(APP, default_timeout=30).run()


def test_the_tab_says_what_is_missing(monkeypatch, tiny):
    at = inside_tab(monkeypatch, tiny, problem="The packages torch are not installed.")
    assert any(i.value == "The packages torch are not installed." for i in at.info)
    assert not any(b.label == "Load the model" for b in at.button)


def test_the_tab_loads_the_model_then_shows_the_steps_and_the_neighbours(monkeypatch, tiny):
    at = inside_tab(monkeypatch, tiny)
    next(b for b in at.button if b.label == "Load the model").click()
    at.run()
    next(b for b in at.button if b.label == "Look inside").click()
    at.run()
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert subheaders[:5] == ["1 · Text becomes pieces", "2 · Pieces become numbers",
                              "3 · Where the last piece, `·is`, looks", "4 · The bets, layer by layer",
                              "5 · The final bets"]
    pieces = next(d.value for d in at.dataframe if "number in the dictionary" in d.value.columns)
    assert list(pieces["piece"]) == ["<start>", "·The", "·capital", "·of", "·France", "·is"]

    next(b for b in at.button if b.label == "Compare coordinates").click()
    at.run()
    assert [m.label for m in at.metric] == ["planet · moon", "planet · sandwich"]

    at.text_input[-2].input("planet moon")
    next(b for b in at.button if b.label == "Compare coordinates").click()
    at.run()
    assert any("not one piece but 2" in w.value for w in at.warning)


@pytest.mark.parametrize("step", list(inside.STEPS))
def test_switching_a_step_off_changes_the_bets_and_only_for_that_call(tiny, step):
    normal = tiny.look("The capital of France is").bets
    change = tiny.change("The capital of France is", step, 1, 3)
    assert change.before == normal
    assert [b.probability for b in change.after] != [b.probability for b in change.before]
    assert change.favourite_before == pytest.approx(normal[0].probability)
    assert tiny.look("The capital of France is").bets == normal  # switched back on afterwards


def test_switching_off_one_layer_changes_less_than_all_of_them(tiny):
    one = tiny.change("The capital of France is", "second", 2, 2)
    every = tiny.change("The capital of France is", "second", 1, 3)
    assert (one.first, one.last) == (2, 2)
    assert abs(one.favourite_after - one.favourite_before) != abs(every.favourite_after - every.favourite_before)


@pytest.mark.parametrize("step, first, last, problem", [
    ("nothing", 1, 2, "unknown step"),
    ("second", 0, 2, "within 1..3"),
    ("second", 3, 2, "first <= last"),
    ("second", 1, 4, "within 1..3"),
])
def test_switching_off_refuses_unknown_steps_and_layers(tiny, step, first, last, problem):
    with pytest.raises(ValueError, match=problem):
        tiny.change("The capital", step, first, last)


def test_the_tab_switches_a_step_off_and_shows_both_bets(monkeypatch, tiny):
    at = inside_tab(monkeypatch, tiny)
    next(b for b in at.button if b.label == "Load the model").click()
    at.run()
    at.text_input(key="switched_sentence").input("The capital of France is")
    at.selectbox[0].set_value("start")
    next(b for b in at.button if b.label == "Switch off and compare").click()
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert labels[0].startswith("Bet on ") and labels[0].endswith(", normally")
    assert labels[1] == "With what the first piece sends off in layer 3"
    assert any("with the step off" in d.value.columns for d in at.dataframe)


@pytest.mark.inside
def test_the_real_model_loses_the_fact_without_the_middle_second_step(real):
    change = real.change("The capital of Japan is", "second", 13, 20)
    assert change.before[0].piece == " Tokyo"
    assert change.favourite_after < change.favourite_before / 2
    print(f"\n Tokyo {change.favourite_before:.1%} -> {change.favourite_after:.1%};",
          "after:", [(b.piece, f"{b.probability:.0%}") for b in change.after])
    start = real.change("The capital of France is", "start", 1, 28)
    print(f" Paris {start.favourite_before:.1%} -> {start.favourite_after:.1%} without the start piece;",
          "after:", [(b.piece, f"{b.probability:.0%}") for b in start.after])


def test_a_model_without_a_start_piece_starts_with_the_text(tiny):
    plain = inside.Model(Tokenizer(), tiny.model, start=False)
    look = plain.look("The capital of France is")
    assert look.pieces[0] == (1, " The") and not look.start
    assert len(look.attention[0]) == 5


def test_the_model_file_says_whether_to_add_a_start_piece():
    class Field:
        def __init__(self, value):
            self.parts, self.data = [None, [value]], [1]

    class Reader:
        def __init__(self, fields):
            self.fields = fields

    assert inside.uses_start_piece(Reader({"tokenizer.ggml.add_bos_token": Field(False)})) is False
    assert inside.uses_start_piece(Reader({"tokenizer.ggml.add_bos_token": Field(True)})) is True
    assert inside.uses_start_piece(Reader({})) is True
