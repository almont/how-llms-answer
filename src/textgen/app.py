"""Generator page: a theme becomes a short chronicle, and every drawn piece can be inspected.

Run with: uv run streamlit run src/textgen/app.py
"""

import html

import streamlit as st

from textgen import config
from textgen.generate import Finished, Result, stream

REASONS = {"stop": "the model drew its end piece", "length": f"it reached the limit of {config.MAX_PIECES} pieces"}


def visible(piece: str) -> str:
    return piece.replace(" ", "·").replace("\n", "↵")


def highlighted(result: Result) -> str:
    """The text as HTML: pieces the draw took against the favourite are marked; hover shows the bets."""
    spans = []
    for piece in result.pieces:
        bets = "\n".join(f"{visible(b.piece)}  {b.probability:.1%}" for b in piece.bets)
        style = "" if piece.favourite else "background:#ffe08a;border-radius:3px;"
        text = html.escape(piece.text).replace("\n", "<br>")
        spans.append(f'<span title="{html.escape(bets)}" style="{style}">{text}</span>')
    return f'<div style="line-height:1.8">{"".join(spans)}</div>'


st.set_page_config(page_title="How an LLM writes", layout="wide")
st.title("From a theme to a text, one piece at a time")

with st.sidebar:
    temperature = st.slider("Temperature", 0.0, 1.5, config.TEMPERATURE, 0.1,
                            help="0: the strongest bet always wins. Higher: weaker bets win more often.")
    st.caption(f"Model: {config.MODEL} · draw among the top {config.TOP_K} bets, top_p {config.TOP_P} · "
               f"limit {config.MAX_PIECES} pieces")
    st.caption("The percentages are the model's own bets. Temperature does not change them; "
               "it only changes how the piece is drawn from them.")

with st.form("write"):
    theme = st.text_input("Theme", placeholder="A day at Copacabana beach")
    asked = st.form_submit_button("Write")

if asked and theme.strip():
    result = Result("")
    live = st.empty()
    for item in stream(theme, temperature):
        if isinstance(item, Finished):
            result.reason = item.reason
        else:
            result.pieces.append(item)
            live.markdown("".join(p.text for p in result.pieces) + " ▌")
    live.empty()
    result.text = "".join(p.text for p in result.pieces)
    st.session_state.update(result=result, used_temperature=temperature)

if "result" in st.session_state:  # kept across reruns, such as the toggle below
    result = st.session_state.result
    st.markdown(result.text)

    st.divider()
    st.subheader("Inside")
    left, middle, right = st.columns(3)
    left.metric("Pieces drawn", len(result.pieces))
    middle.metric("Not the favourite", result.surprises,
                  help="Pieces where the draw picked a weaker bet than the strongest one.")
    right.metric("Temperature", st.session_state.used_temperature)
    st.caption(f"Stopped because {REASONS.get(result.reason, result.reason)}.")

    st.markdown("Pieces on yellow were not the model's favourite. Hover any piece to see its bets.")
    st.markdown(highlighted(result), unsafe_allow_html=True)

    only_surprises = st.toggle("Show only the pieces that were not the favourite")
    rows = [{"#": n, "piece": visible(p.text), "its bet": f"{p.probability:.1%}",
             "favourite": visible(p.bets[0].piece) if p.bets else "",
             "top bets": "   ".join(f"{visible(b.piece)} {b.probability:.0%}" for b in p.bets)}
            for n, p in enumerate(result.pieces, 1) if not (only_surprises and p.favourite)]
    st.dataframe(rows, hide_index=True, use_container_width=True)
