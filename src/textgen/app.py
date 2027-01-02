"""Generator page: a theme becomes a short chronicle, and every drawn piece can be inspected.

Run with: uv run streamlit run src/textgen/app.py
Tab "Write": one text and its pieces. Tab "Compare": the same theme at two temperatures, and where they split.
Tab "Inside the model": the same model run here, on the CPU, to show the steps before the bets (textgen.inside).
"""

import html

import streamlit as st

from textgen import config, inside
from textgen.generate import Piece, Result, first_split, generate

REASONS = {"stop": "the model drew its end piece", "length": f"it reached the limit of {config.MAX_PIECES} pieces"}


def visible(piece: str) -> str:
    return piece.replace(" ", "·").replace("\n", "↵")


def highlighted(result: Result, split: int | None = None) -> str:
    """The text as HTML: pieces the draw took against the favourite are on yellow; hover shows the bets.
    From piece `split` on, the text is underlined: there it differs from the other text."""
    spans = []
    for n, piece in enumerate(result.pieces):
        bets = "\n".join(f"{visible(b.piece)}  {b.probability:.1%}" for b in piece.bets)
        style = "" if piece.favourite else "background:#ffe08a;border-radius:3px;"
        if split is not None and n == split:
            spans.append('<span style="color:#c0392b;font-weight:bold">⟩</span>')
        if split is not None and n >= split:
            style += "text-decoration:underline dotted #c0392b;"
        text = html.escape(piece.text).replace("\n", "<br>")
        spans.append(f'<span title="{html.escape(bets)}" style="{style}">{text}</span>')
    return f'<div style="line-height:1.8">{"".join(spans)}</div>'


def written_live(theme: str, temperature: float, where) -> Result:
    """Generate, showing the text in `where` as each piece is drawn."""
    progress = where.empty()
    live = where.empty()
    progress.info("⏳ Waiting for the model's first piece… (the first call after loading takes a few seconds)")
    drawn: list[Piece] = []

    def show(piece: Piece) -> None:
        drawn.append(piece)
        progress.caption(f"⏳ Writing… {len(drawn)} pieces drawn")
        live.markdown("".join(p.text for p in drawn) + " ▌")

    try:
        return generate(theme, temperature, on_piece=show)
    finally:
        progress.empty()
        live.empty()


EMPTY_THEME = "Type a theme first: the grey text in the box is only an example."


def summary(where, result: Result, temperature: float) -> None:
    left, middle, right = where.columns(3)
    left.metric("Pieces drawn", len(result.pieces))
    middle.metric("Not the favourite", result.surprises,
                  help="Pieces where the draw picked a weaker bet than the strongest one.")
    right.metric("Temperature", temperature)
    where.caption(f"Stopped because {REASONS.get(result.reason, result.reason)}.")


def bets_table(piece: Piece) -> list[dict]:
    return [{"bet": visible(b.piece), "probability": f"{b.probability:.1%}",
             "drawn": "← drawn" if b.piece == piece.text else ""} for b in piece.bets]


st.set_page_config(page_title="How an LLM writes", layout="wide")
st.title("From a theme to a text, one piece at a time")

with st.sidebar:
    st.caption(f"Model: {config.MODEL} · draw among the top {config.TOP_K} bets, top_p {config.TOP_P} · "
               f"limit {config.MAX_PIECES} pieces")
    st.caption("The percentages are the model's own bets. Temperature does not change them; "
               "it only changes how the piece is drawn from them.")

write_tab, compare_tab, inside_tab = st.tabs(["Write", "Compare", "Inside the model"])

with write_tab:
    with st.form("write"):
        theme = st.text_input("Theme", placeholder="A day at Copacabana beach")
        temperature = st.slider("Temperature", 0.0, 1.5, config.TEMPERATURE, 0.1,
                                help="0: the strongest bet always wins. Higher: weaker bets win more often.")
        asked = st.form_submit_button("Write")

    if asked and not theme.strip():
        st.warning(EMPTY_THEME)
    elif asked:
        st.session_state.update(result=written_live(theme, temperature, st), used_temperature=temperature)

    if "result" in st.session_state:  # kept across reruns, such as the toggle below
        result = st.session_state.result
        st.markdown(result.text)

        st.divider()
        st.subheader("Inside")
        summary(st, result, st.session_state.used_temperature)
        st.markdown("Pieces on yellow were not the model's favourite. Hover any piece to see its bets.")
        st.markdown(highlighted(result), unsafe_allow_html=True)

        only_surprises = st.toggle("Show only the pieces that were not the favourite")
        rows = [{"#": n, "piece": visible(p.text), "its bet": f"{p.probability:.1%}",
                 "favourite": visible(p.bets[0].piece) if p.bets else "",
                 "top bets": "   ".join(f"{visible(b.piece)} {b.probability:.0%}" for b in p.bets)}
                for n, p in enumerate(result.pieces, 1) if not (only_surprises and p.favourite)]
        st.dataframe(rows, hide_index=True, use_container_width=True)

with compare_tab:
    with st.form("compare"):
        compare_theme = st.text_input("Theme", placeholder="A day at Copacabana beach", key="compare_theme")
        left_t, right_t = st.columns(2)
        temp_a = left_t.slider("Temperature A", 0.0, 1.5, 0.0, 0.1)
        temp_b = right_t.slider("Temperature B", 0.0, 1.5, 1.2, 0.1)
        compared = st.form_submit_button("Compare")

    if compared and not compare_theme.strip():
        st.warning(EMPTY_THEME)
    elif compared:
        col_a, col_b = st.columns(2)
        col_a.markdown(f"**A · temperature {temp_a}**")
        col_b.markdown(f"**B · temperature {temp_b}**")
        waiting_b = col_b.empty()
        waiting_b.caption("⏸ Starts when A is finished.")
        a = written_live(compare_theme, temp_a, col_a)
        waiting_b.empty()
        b = written_live(compare_theme, temp_b, col_b)
        st.session_state.compared = (a, temp_a, b, temp_b)

    if "compared" in st.session_state:
        a, temp_a, b, temp_b = st.session_state.compared
        split = first_split(a, b)

        st.subheader("Where they split")
        if split is None:
            st.markdown("The two texts are **identical**: every draw picked the same piece.")
        elif split >= min(len(a.pieces), len(b.pieces)):
            st.markdown(f"The texts are identical for the first **{split}** pieces; then one of them stops.")
        else:
            st.markdown(f"Both texts are identical for the first **{split}** pieces, then take different pieces "
                        f"at piece **{split + 1}**. Up to there both read the same text, so the model's bets "
                        f"should be the same on both sides: the difference comes from the draw.")
            shared = "".join(p.text for p in a.pieces[:split])
            st.caption("Shared beginning, the last words before the split:")
            st.code("…" + shared[-200:] if len(shared) > 200 else shared, language=None, wrap_lines=True)
            bets_a, bets_b = st.columns(2)
            bets_a.markdown(f"**A** drew `{visible(a.pieces[split].text)}`")
            bets_a.dataframe(bets_table(a.pieces[split]), hide_index=True, use_container_width=True)
            bets_b.markdown(f"**B** drew `{visible(b.pieces[split].text)}`")
            bets_b.dataframe(bets_table(b.pieces[split]), hide_index=True, use_container_width=True)
            if [x.piece for x in a.pieces[split].bets] != [x.piece for x in b.pieces[split].bets]:
                st.caption("The bets differ slightly between the two sides here. Tiny differences in the "
                           "arithmetic can do that, most often on the first run after the model loads.")

        st.divider()
        col_a, col_b = st.columns(2)
        for col, result, temp in ((col_a, a, temp_a), (col_b, b, temp_b)):
            col.markdown(f"**{'A' if result is a else 'B'} · temperature {temp}**")
            col.markdown(highlighted(result, split), unsafe_allow_html=True)
            summary(col, result, temp)
        st.caption("Yellow: not the favourite. Dotted underline after ⟩: where this text differs from the other.")


@st.cache_resource(show_spinner=False)
def inside_model() -> inside.Model:
    return inside.load()  # once per server, shared by every visitor


def show_look(look: inside.Look) -> None:
    last = visible(look.pieces[-1][1])

    st.subheader("1 · Text becomes pieces")
    st.dataframe([{"#": n, "piece": visible(p), "number in the dictionary": number}
                  for n, (number, p) in enumerate(look.pieces)], hide_index=True)
    if look.start:
        st.caption(f"`{look.pieces[0][1]}` is the start piece. Ollama adds it too, and the model always expects it.")
    else:
        st.caption("This model uses no start piece: the text's own first piece comes first.")

    st.subheader("2 · Pieces become numbers")
    shown = len(look.coordinates[0])
    st.dataframe([{"piece": visible(p), **{str(i + 1): round(c, 3) for i, c in enumerate(row)}, "…": "…"}
                  for (_, p), row in zip(look.pieces, look.coordinates)], hide_index=True)
    st.caption(f"The first {shown} of the {look.size:,} coordinates of each piece, before any layer. "
               "Below, compare the coordinates of single words.")

    st.subheader(f"3 · Where the last piece, `{last}`, looks")
    columns = [f"{n} {visible(p)}" for n, (_, p) in enumerate(look.pieces)]
    st.dataframe([{"layer": n, **{c: f"{share:.0%}" for c, share in zip(columns, row)}}
                  for n, row in enumerate(look.attention, 1)], hide_index=True)
    st.caption("How the last piece shares its attention among the pieces up to itself, in each layer "
               "(averaged over the layer's heads). Most of it goes to the first piece, in any sentence. The start "
               "piece only sees itself, so it brings nothing about the sentence, but the model relies on it: "
               "removing what it sends changes the favourite in most sentences.")

    favourite = look.bets[0].piece
    st.subheader("4 · The bets, layer by layer")
    st.line_chart({f"bet on {visible(favourite)}": [layer.final_favourite for layer in look.layers]},
                  x_label="layer (0: before any layer)", y_label="probability")
    st.dataframe([{"layer": layer.number, "strongest bet": visible(layer.bets[0].piece),
                   "its bet": f"{layer.bets[0].probability:.1%}",
                   f"bet on {visible(favourite)}": f"{layer.final_favourite:.1%}"} for layer in look.layers],
                 hide_index=True)
    st.caption("What the model would bet if it stopped after each layer: the coordinates of the last piece "
               "at that point go through the same final step as after the last layer.")

    st.subheader("5 · The final bets")
    st.dataframe([{"bet": visible(b.piece), "probability": f"{b.probability:.1%}"} for b in look.bets],
                 hide_index=True)
    st.caption("The same kind of bets Ollama sends back. The weights are the same file, but computed here in "
               "a different way (on the CPU, in bfloat16), so the percentages can differ slightly.")


def show_change(change: inside.Change) -> None:
    favourite = visible(change.before[0].piece)
    layers = f"layer {change.first}" if change.first == change.last else f"layers {change.first} to {change.last}"
    left, right = st.columns(2)
    left.metric(f"Bet on {favourite}, normally", f"{change.favourite_before:.1%}")
    right.metric(f"With {inside.STEPS[change.step]} off in {layers}", f"{change.favourite_after:.1%}",
                 delta=f"{(change.favourite_after - change.favourite_before) * 100:+.1f} points")
    left.dataframe([{"normal bets": visible(b.piece), "probability": f"{b.probability:.1%}"} for b in change.before],
                   hide_index=True)
    right.dataframe([{"with the step off": visible(b.piece), "probability": f"{b.probability:.1%}"}
                     for b in change.after], hide_index=True)
    st.caption("Measured on a few sentences with llama3.2:3b: switching off the first layers breaks everything; the "
               "second step of layers 13 to 20 matters most for facts from memory; what the start piece sends brings "
               "nothing about the sentence, but the bets fall apart without it. Other models use other layers: in "
               "qwen3:4b it is layers 29 to 32 of 36.")


with inside_tab:
    st.markdown("Ollama only sends back the final bets. This tab runs the same `llama3.2:3b` weights here, "
                "on the CPU, to show the steps before them, as in the explainer's sections.")
    problem = inside.missing()
    if problem:
        st.info(problem)
    elif not st.session_state.get("inside_loaded"):
        st.caption("Loading takes about 1.5 minutes and 9 GB of memory, once while the page server runs.")
        if st.button("Load the model"):
            with st.spinner("⏳ Loading llama3.2:3b on the CPU…"):
                inside_model()
            st.session_state.inside_loaded = True
            st.rerun()
    else:
        model = inside_model()
        with st.form("inside"):
            sentence = st.text_input("The beginning of a sentence", value="The capital of France is")
            looked = st.form_submit_button("Look inside")
        if looked and not sentence.strip():
            st.warning("Type the beginning of a sentence first.")
        elif looked:
            with st.spinner("⏳ Running the pieces through the layers…"):
                st.session_state.inside_look = model.look(sentence)
        if "inside_look" in st.session_state:
            show_look(st.session_state.inside_look)

        st.divider()
        st.subheader("Switch a step off")
        st.markdown("Remove one step in a range of layers and see how the final bets change. "
                    "The scripts in `measurements/` run the same tests on many sentences.")
        layer_count = model.model.config.num_hidden_layers
        with st.form("switch_off"):
            switched_sentence = st.text_input("The beginning of a sentence", value="The capital of Japan is",
                                              key="switched_sentence")
            step = st.selectbox("Step to switch off", list(inside.STEPS), format_func=inside.STEPS.get)
            first, last = st.slider("In layers", 1, layer_count, (min(13, layer_count), min(20, layer_count)))
            switched = st.form_submit_button("Switch off and compare")
        if switched and not switched_sentence.strip():
            st.warning("Type the beginning of a sentence first.")
        elif switched:
            with st.spinner("⏳ Running the sentence twice: normally and with the step off…"):
                st.session_state.inside_change = model.change(switched_sentence, step, first, last)
        if "inside_change" in st.session_state:
            show_change(st.session_state.inside_change)

        st.divider()
        st.subheader("Which words have nearby coordinates?")
        with st.form("neighbours"):
            word = st.text_input("A word", value="planet")
            others = st.text_input("Compare it with (separated by commas)", value="moon, sandwich")
            near = st.form_submit_button("Compare coordinates")
        if near:
            try:
                st.session_state.found_neighbours = (
                    word, model.neighbours(word),
                    [(o.strip(), model.similarity(word, o)) for o in others.split(",") if o.strip()],
                )
            except ValueError as refused:
                st.warning(f"{refused}. Only one-piece words have coordinates of their own.")
        if "found_neighbours" in st.session_state:
            word, found, compared_with = st.session_state.found_neighbours
            for (other, similarity), col in zip(compared_with, st.columns(max(len(compared_with), 1))):
                col.metric(f"{word} · {other}", f"{similarity:.3f}")
            st.dataframe([{"nearest piece": visible(n.piece), "similarity": round(n.similarity, 3)} for n in found],
                         hide_index=True)
            st.caption("Similarity of the coordinates before any layer: 1 means the same direction, "
                       "0 unrelated. The nearest pieces are often the same word in another spelling.")
