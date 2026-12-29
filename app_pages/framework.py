import html

import streamlit as st

from app_core import engine, knowledge, ui

M = engine.manifest()
data = engine.reviews()
ui.header("Usability framework",
          "Thirteen usability sub-characteristics unified from ISO/IEC 9126, ISO/IEC 25010:2023 and FURPS+, with a "
          "fourteenth label, No Concern, for reviews that do not raise a usability issue.",
          eyebrow="ISO/IEC 9126 · ISO/IEC 25010 · FURPS+")

counts = data["label_name"].value_counts() if len(data) else {}
ui.kpis([("Expert-validated reviews", f"{M['n_reviews']:,}", "single-label reviews used for training"),
         ("Apps", M.get("n_apps") or "–", f"{M.get('n_categories') or '–'} categories"),
         ("Usability labels", 13, "+ No Concern"),
         ("Quality models", 3, "ISO 9126 · ISO 25010 · FURPS+")])

st.html('<div class="ul-muted" style="margin-bottom:8px">Colours group the labels into themes for readability: '
        + " ".join(ui.theme_chip(t) for t in knowledge.THEMES) + "</div>")

order = [l for t in knowledge.THEMES for l in knowledge.LABELS if knowledge.LABELS[l]["theme"] == t]
for i in range(0, len(order), 3):
    cols = st.columns(3)
    for col, lab in zip(cols, order[i:i + 3]):
        info, th = knowledge.info(lab), knowledge.theme_of(lab)
        n = int(counts.get(lab, 0)) if len(data) else 0
        col.html(f'<div class="ul-label-card" style="border-top-color:{th["color"]}"><h4>{html.escape(lab)}</h4>'
                 f'<div class="ul-muted">{html.escape(info["standards"])}</div><p>{html.escape(info["definition"])}</p>'
                 f'<p><b>Typical cues:</b> {html.escape(info["cues"])}</p><div class="ul-muted">{n:,} reviews in the dataset</div></div>')
    st.write("")

if len(data):
    st.divider()
    st.subheader("Explore the dataset")
    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        cats = ["All categories"] + sorted(data["category"].dropna().unique()) if "category" in data else ["All categories"]
        cat = st.selectbox("App category", cats)
        sub = data if cat == "All categories" else data[data["category"] == cat]
        s = sub["label_name"].value_counts().sort_values()
        st.markdown(f"##### Label distribution · {cat} ({len(sub):,} reviews)")
        ui.show(ui.hbar(s.values, s.index, hover="%{y}: %{x} reviews"))
    with c2:
        lab = st.selectbox("Show example reviews for", order + ["No Concern"])
        ex = sub[sub["label_name"] == lab]
        st.markdown(f"##### {len(ex):,} reviews labelled {lab}")
        for t, app in ex.sample(min(6, len(ex)), random_state=1)[["text", "app"]].itertuples(index=False):
            st.html(f'<div class="ul-sim"><div class="ul-sim-text">{html.escape(ui.clip(t, 350))}</div>'
                    f'<span class="ul-muted">{html.escape(str(app)) if isinstance(app, str) else ""}</span></div>')

ui.footer()
