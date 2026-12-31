from __future__ import annotations

PAGES = ("SCOUT", "DRAFT LAB", "SERIES SIM")
FOOTER = "Not endorsed by Riot Games. Data: see DATA_NOTICE.md."


def main() -> None:
    import streamlit as st

    from gamefive.ui import draft_lab, scout, series_sim
    from gamefive.ui.data_access import load_summary
    st.set_page_config(page_title="GAMEFIVE", page_icon="📊", layout="wide")
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .stApp { background: #101318; color: #e6edf3; font-family: Inter, sans-serif; }
        [data-testid="stSidebar"] { background: #171c24; }
        h1, h2, h3 { letter-spacing: -0.02em; }
        .stButton button[kind="primary"] { background: #00a98f; border-color: #00a98f; }
        .gamefive-footer { color: #a4adba; border-top: 1px solid #29313b; padding-top: 0.8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    try:
        with st.spinner("Loading matchup summary…"):
            summary = load_summary()
    except (FileNotFoundError, OSError, TypeError, ValueError) as error:
        st.error(f"Unable to load the GAMEFIVE summary: {error}")
        st.caption(FOOTER)
        st.stop()

    with st.sidebar:
        st.title("GAMEFIVE")
        requested_page = st.query_params.get("screen")
        if "screen" not in st.session_state and requested_page in PAGES:
            st.session_state["screen"] = requested_page
        page = st.radio("Screen", PAGES, key="screen")
        st.caption(summary.get("source", "Summary source unavailable"))
    if summary.get("synthetic"):
        st.warning("Synthetic demo data. Not real matches.")

    renderers = {"SCOUT": scout.render, "DRAFT LAB": draft_lab.render, "SERIES SIM": series_sim.render}
    try:
        renderers[page](summary)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        st.error(f"{page} is unavailable: {error}")
    st.markdown(f'<div class="gamefive-footer">{FOOTER}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()