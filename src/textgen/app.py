"""Generator page: a theme becomes a short chronicle, and every drawn piece can be inspected.

Run with: uv run streamlit run src/textgen/app.py
Tab "Write": one text and its pieces. Tab "Compare": the same theme at two temperatures, and where they split.
"""

import html

import streamlit as st

from textgen import config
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

write_tab, compare_tab = st.tabs(["Write", "Compare"])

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
