"""The page, with Streamlit AppTest and the fake Ollama."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "src" / "textgen" / "app.py")


def written(ollama) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("A day at Copacabana beach")
    at.button[0].click()
    return at.run()


def test_the_page_shows_the_text_and_what_happened_inside(ollama):
    at = written(ollama)
    assert not at.exception
    assert any(m.value == "The sea hums" for m in at.markdown)
    assert {m.label: m.value for m in at.metric} == {"Pieces drawn": "3", "Not the favourite": "1", "Temperature": "0.8"}
    assert any("Stopped because the model drew its end piece" in c.value for c in at.caption)
    assert ollama.sent[0]["options"]["temperature"] == 0.8


def test_the_text_survives_the_filter_toggle_and_the_filter_keeps_only_surprises(ollama):
    at = written(ollama)
    assert len(at.dataframe[0].value) == 3
    at.toggle[0].set_value(True)
    at.run()
    assert any(m.value == "The sea hums" for m in at.markdown)
    assert list(at.dataframe[0].value["piece"]) == ["·hums"]
    assert len(ollama.sent) == 1  # the toggle did not call the model again


def compared(ollama) -> AppTest:
    from tests.conftest import FAVOURITES
    ollama.state["by_temperature"] = {0.0: FAVOURITES}
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input(key="compare_theme").input("A day at Copacabana beach")
    at.button[1].click()
    return at.run()


def test_compare_writes_at_both_temperatures_and_shows_the_split_with_the_same_bets(ollama):
    at = compared(ollama)
    assert not at.exception
    assert [body["options"]["temperature"] for body in ollama.sent] == [0.0, 1.2]
    assert any("identical for the first **2** pieces" in m.value and "at piece **3**" in m.value for m in at.markdown)
    assert any(m.value == "**A** drew `·is`" for m in at.markdown)
    assert any(m.value == "**B** drew `·hums`" for m in at.markdown)
    tables = [list(d.value["bet"]) for d in at.dataframe]
    assert tables == [["·is", "·hums", "·was"], ["·is", "·hums", "·was"]]


def test_compare_says_so_when_the_texts_are_identical(ollama):
    ollama.state["by_temperature"] = {}
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input(key="compare_theme").input("theme")
    at.button[1].click()
    at.run()
    assert any("**identical**" in m.value for m in at.markdown)


def test_an_empty_theme_says_why_nothing_was_written(ollama):
    at = AppTest.from_file(APP, default_timeout=30).run()
    for button in (0, 1):  # Write, then Compare
        at.button[button].click()
        at.run()
        assert [w.value for w in at.warning] == ["Type a theme first: the grey text in the box is only an example."]
    assert ollama.sent == []


def test_the_progress_messages_are_gone_when_the_text_is_done(ollama):
    at = compared(ollama)
    assert not any("Waiting for the model" in i.value for i in at.info)
    assert not any("Writing…" in c.value or "Starts when A" in c.value for c in at.caption)
