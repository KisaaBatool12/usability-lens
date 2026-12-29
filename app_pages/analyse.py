import html

import numpy as np
import pandas as pd
import streamlit as st

from app_core import engine, knowledge, ui

M = engine.manifest()
LABELS = M["labels"]
ui.header("Review analysis",
          "Enter a mobile app review to identify the usability concern it raises. The prediction is accompanied by a "
          "word-level explanation and design recommendations for the development team.",
          eyebrow="Usability concern classification")

samples = engine.sample_reviews()


def use_sample():
    pick = st.session_state.get("sample_pick")
    if pick:
        st.session_state.review_text = samples[pick]


def sync_model():
    st.session_state.model_key = st.session_state.model_key_page


st.session_state.model_key_page = st.session_state.model_key      # keep in step with the sidebar choice
text = st.text_area("Enter a review", key="review_text", height=130, max_chars=3000,
                    placeholder="e.g. I can't find where to change my password, the settings menu is a mess.")
st.pills("Or try an example", list(samples), key="sample_pick", on_change=use_sample)

with st.container(border=True):
    o1, o2 = st.columns([1.5, 1], gap="large")
    o1.segmented_control("Model", M["models"], key="model_key_page", on_change=sync_model, required=True,
                         format_func=lambda k: M["model_meta"][k]["name"] + (" ★" if k == M["best_model"] else ""),
                         help="★ = most accurate on the test set. Smaller models answer faster.")
    with o2:
        st.write("")
        compare = st.toggle("Compare all models", value=False, help="Runs every deployed model plus a classical TF-IDF model.")
        explain_on = st.toggle("Explain the prediction", value=True,
                               help="Removes one word at a time and measures how much the prediction depends on it.")
go_btn = st.button("Identify usability label", type="primary", icon=":material/label:")

if go_btn and not text.strip():
    st.warning("Type or paste a review first.")
if go_btn and text.strip():
    st.session_state.last = {"text": text.strip(), "model": st.session_state.model_key, "compare": compare, "explain": explain_on}

run = st.session_state.get("last")
if run:
    text, key = run["text"], run["model"]
    model = engine.get_model(key)
    probs = model.predict_proba([text])[0]
    order = np.argsort(-probs)
    label, conf = LABELS[order[0]], float(probs[order[0]])
    tone_name, _ = engine.tone(text)
    if len(text.split()) < 3:
        st.info("Very short reviews carry little information; the prediction may be unreliable.")

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        ui.result_card(label, conf, M["model_meta"][key]["name"], tone_name, runner_up=(LABELS[order[1]], float(probs[order[1]])))
        st.write("")
        ui.recommendation_block(label, tone_name)
    with right:
        st.markdown("##### Label probabilities")
        ui.show(ui.prob_chart(probs, LABELS))
        if run["explain"]:
            st.markdown("##### Why this label")
            with st.spinner("Measuring word importance…"):
                ex = engine.explain(model, text, int(order[0]))
            if ex is None:
                st.caption("Explanations are shown for reviews of up to 60 words.")
            else:
                ui.highlight(*ex)
                st.caption("Darker highlight = the prediction depends more on that word (removing it lowers the "
                           "probability of the predicted label). Hover a word for the exact value.")

    if run["compare"]:
        st.markdown("#### All models")
        rows = []
        for k in M["models"]:
            p = engine.get_model(k).predict_proba([text])[0]
            meta = M["model_meta"][k]
            rows.append({"Model": meta["name"], "Predicted label": LABELS[int(p.argmax())], "Confidence": float(p.max()),
                         "Test macro-F1": meta.get("test_macro_f1")})
        pipe_p = engine.classical_proba([text])[0]
        _, cf1 = engine.classical_model()
        rows.append({"Model": "TF-IDF + logistic regression", "Predicted label": LABELS[int(pipe_p.argmax())],
                     "Confidence": float(pipe_p.max()), "Test macro-F1": round(cf1, 4)})
        cmp = pd.DataFrame(rows)
        votes = cmp["Predicted label"].value_counts()
        st.dataframe(cmp, hide_index=True, width="stretch",
                     column_config={"Confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                    "Test macro-F1": st.column_config.NumberColumn(format="%.3f")})
        if votes.iloc[0] == len(cmp):
            st.success(f"All {len(cmp)} models agree: **{votes.index[0]}**.")
        else:
            st.info(f"{votes.iloc[0]} of {len(cmp)} models choose **{votes.index[0]}**. Disagreement usually means the "
                    "review touches more than one concern or is ambiguous.")

    sim = engine.similar_reviews(text)
    if len(sim):
        st.markdown("#### Similar reviews in the expert-validated dataset")
        st.caption("Found by word overlap (TF-IDF cosine similarity). Their labels were assigned and validated by humans.")
        cols = st.columns(2)
        for i, (_, r) in enumerate(sim.iterrows()):
            meta = " · ".join(html.escape(str(x)) for x in [r.get("app"), r.get("category")] if isinstance(x, str))
            cols[i % 2].html(f'<div class="ul-sim"><div class="ul-sim-text">{html.escape(ui.clip(r["text"], 400))}</div>'
                             f'{ui.badge(r["label_name"], "sm")} <span class="ul-muted">{meta}</span></div>')

ui.footer()
