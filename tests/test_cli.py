"""The command prints the text, and with --inside every piece with its bets."""

from textgen.__main__ import main


def test_prints_the_text_and_a_summary(ollama, capsys):
    assert main(["A day at Copacabana beach", "--temperature", "1.2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("The sea hums")
    assert "3 pieces, 1 not the favourite, temperature 1.2; stopped because the model drew its end piece." in out


def test_inside_lists_each_piece_and_marks_the_surprise(ollama, capsys):
    main(["theme", "--inside"])
    lines = capsys.readouterr().out.splitlines()
    hums = next(line for line in lines if "·hums" in line and "·is 70%" in line)
    assert hums.split()[1] == "*"
    assert "20.0%" in hums


def test_versus_writes_a_second_text_and_shows_where_they_split(ollama, capsys):
    from tests.conftest import FAVOURITES
    ollama.state["by_temperature"] = {0.0: FAVOURITES}
    assert main(["theme", "--temperature", "0", "--versus", "1.2"]) == 0
    out = capsys.readouterr().out
    assert [body["options"]["temperature"] for body in ollama.sent] == [0.0, 1.2]
    assert "Identical for the first 2 pieces, then different at piece 3, after:" in out
    assert "A drew ·is" in out and "B drew ·hums" in out
    assert out.count("bets: ·is 70%  ·hums 20%  ·was 10%") == 2
