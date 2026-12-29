import html

import pandas as pd
import streamlit as st

from app_core import engine, ui

M = engine.manifest()
T = ui.thesis_info()

st.html(f"""
<div class="ul-cover">
  <div class="ul-eyebrow">{html.escape(T['programme'])}</div>
  <h1>{html.escape(T['title'])}</h1>
  <p class="ul-cover-sub">A research demonstrator that classifies mobile app reviews into fine-grained usability
  concerns derived from ISO/IEC 9126, ISO/IEC 25010:2023 and FURPS+, explains each prediction and recommends design
  actions.</p>
  {f'<div class="ul-cover-meta">{html.escape(T["author_line"])}</div>' if T["author_line"] else ""}
</div>""")

# ---- headline numbers ----
lb = engine.result_table("leaderboard.csv")
best_row = lb.sort_values("test_macro_f1", ascending=False).iloc[0] if lb is not None and len(lb) else None
best_dep = M["model_meta"][M["best_model"]]
ui.kpis([
    ("Expert-validated reviews", f"{M['n_reviews']:,}", f"{M.get('n_apps') or '–'} apps · {M.get('n_categories') or '–'} categories"),
    ("Usability labels", "13 + 1", "ISO 9126 · ISO 25010 · FURPS+ (+ No Concern)"),
    ("Best test macro-F1", f"{best_row['test_macro_f1']:.3f}" if best_row is not None else "–",
     best_row["system"] if best_row is not None else ""),
    ("Deployed here", f"{best_dep.get('test_macro_f1', float('nan')):.3f}", f"{best_dep['name']} on a free CPU"),
])

# ---- research pipeline ----
st.markdown("#### Research pipeline")
steps = [
    ("1", "Mining", "Reviews collected from Google Play and the App Store across 13 app categories."),
    ("2", "Framework", "13 usability sub-characteristics unified from ISO/IEC 9126, ISO/IEC 25010:2023 and FURPS+."),
    ("3", "Annotation", "Labels checked by student annotators, then validated by three experts (one academic, two industrial)."),
    ("4", "Modelling", "Encoders (BERT, DistilBERT, RoBERTa, DeBERTa, ELECTRA) and small language models (Qwen3, SmolLM3) "
                       "fine-tuned with class-weighted loss, with and without FlashAttention."),
    ("5", "Evaluation", "Held-out test set, macro-F1, multiple seeds, McNemar and bootstrap significance tests."),
    ("6", "Deployment", "Best models compressed for CPU and served in this app with explanations and recommendations."),
]
cells = "".join(f'<div class="ul-step-card"><div class="ul-step-n">{n}</div><div class="ul-step-t">{t}</div>'
                f'<div class="ul-step-d">{html.escape(d)}</div></div>' for n, t, d in steps)
st.html(f'<div class="ul-pipeline">{cells}</div>')

# ---- what you can do ----
st.markdown("#### Explore the app")
c1, c2, c3 = st.columns(3, gap="medium")
with c1:
    with st.container(border=True, height=190):
        st.markdown("**Classify a review**")
        st.caption("Enter any review to get its usability label, an explanation of the words behind it, and recommended actions.")
        st.page_link("app_pages/analyse.py", label="Open review analysis", icon=":material/arrow_forward:")
with c2:
    with st.container(border=True, height=190):
        st.markdown("**Analyse an app**")
        st.caption("Label many reviews at once, compare platforms and get a prioritised usability action plan.")
        st.page_link("app_pages/batch.py", label="Open app report", icon=":material/arrow_forward:")
with c3:
    with st.container(border=True, height=190):
        st.markdown("**Compare categories**")
        st.caption("See which usability concerns each app category and platform raises most often.")
        st.page_link("app_pages/categories.py", label="Open category insights", icon=":material/arrow_forward:")

# ---- results snapshot ----
if lb is not None and len(lb):
    st.markdown("#### Results at a glance")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        top = lb.sort_values("test_macro_f1", ascending=False).head(8).iloc[::-1]
        colors = [ui.ROSE if s == top["system"].iloc[-1] else "#e8b4c8" if "language model" in str(f).lower() else ui.GREY
                  for s, f in zip(top["system"], top["family"])]
        fig = ui.hbar(top["test_macro_f1"].values, top["system"], fmt=".3f", color=colors, hover="%{y}: macro-F1 %{x:.4f}")
        ui.show(fig)
        st.caption("Test macro-F1 of the eight best systems (single models averaged over seeds). Dark pink = best "
                   "system, light pink = small language models, grey = encoders. Full results on the Model performance page.")
    with right:
        fam = lb.groupby("family")["test_macro_f1"].max().sort_values(ascending=False)
        st.markdown("**Best score per model family**")
        st.dataframe(fam.rename("Best macro-F1").reset_index().rename(columns={"family": "Family"}), hide_index=True,
                     width="stretch", column_config={"Best macro-F1": st.column_config.NumberColumn(format="%.3f")})
        st.page_link("app_pages/performance.py", label="All results and significance", icon=":material/leaderboard:")

ui.footer()
