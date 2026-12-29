"""UsabilityLens: classifies mobile-app reviews into usability concerns (ISO 9126, ISO 25010, FURPS+) and recommends fixes.

Run locally:  streamlit run streamlit_app.py
"""
import html
from pathlib import Path

import streamlit as st

from app_core import engine, ui

st.set_page_config(page_title="UsabilityLens · usability concerns in app reviews", page_icon=str(Path(__file__).parent / "assets" / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
ui.load_css()

M = engine.manifest()
if "model_key" not in st.session_state:
    st.session_state.model_key = M["default_model"]

pages = {
    "": [st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True)],
    "Classify": [
        st.Page("app_pages/analyse.py", title="Review analysis", icon=":material/search:"),
        st.Page("app_pages/batch.py", title="App report", icon=":material/insights:"),
    ],
    "Insights": [
        st.Page("app_pages/categories.py", title="Category insights", icon=":material/category:"),
        st.Page("app_pages/performance.py", title="Model performance", icon=":material/leaderboard:"),
    ],
    "Research": [
        st.Page("app_pages/framework.py", title="Usability framework", icon=":material/menu_book:"),
        st.Page("app_pages/about.py", title="About & limitations", icon=":material/info:"),
    ],
}
nav = st.navigation(pages)
st.logo(str(ui.ASSETS / "logo.svg"), icon_image=str(ui.ASSETS / "icon.svg"), size="large")

with st.sidebar:
    st.html('<div class="ul-side-tag">Automated identification of usability concerns in mobile app reviews</div>')
    metas = M["model_meta"]
    keys = [k for k in M["models"]]
    st.radio("Model", keys, key="model_key",
             format_func=lambda k: f'{metas[k]["name"]}' + ("  ★" if k == M["best_model"] else ""))
    m = metas[st.session_state.model_key]
    f1 = f'{m["test_macro_f1"]:.3f}' if "test_macro_f1" in m else "–"
    speed = f'{m["cpu_ms_per_review"]:.0f} ms' if "cpu_ms_per_review" in m else "–"
    st.html(f'<div class="ul-side-model"><b>{html.escape(m["name"])}</b><br>{html.escape(m.get("description", ""))}'
            f'<br><br>Test macro-F1: <b>{f1}</b><br>Model size: <b>{m.get("size_mb", "–")} MB</b> ({"int8" if "int8" in str(m.get("precision", "int8")) else "not compressed"})'
            f'<br>Speed: <b>{speed}</b> per review (measured on Colab CPU)</div>')
    st.caption(f'{M["n_reviews"]:,} expert-validated reviews · {M.get("n_apps") or "–"} apps · {len(M["labels"])} labels')

nav.run()
