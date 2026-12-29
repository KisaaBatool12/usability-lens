import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_core import engine, ui

M = engine.manifest()
ui.header("Model performance",
          f"Results of all thesis experiments on the same held-out test set of {M['n_test']:,} expert-validated "
          "reviews. The evaluation metric is macro-F1, which weights all 14 labels equally.",
          eyebrow="Experimental results")

tab1, tab2, tab3, tab4 = st.tabs(["Leaderboard", "Deployed models", "Per-label results", "Attention efficiency"])

with tab1:
    lb = engine.result_table("leaderboard.csv")
    if lb is None or lb.empty:
        st.info("No leaderboard in the bundle.")
    else:
        lb = lb.sort_values("test_macro_f1")
        fams = list(dict.fromkeys(lb.sort_values("test_macro_f1", ascending=False)["family"]))
        color = {f: ui.SERIES[i % len(ui.SERIES)] for i, f in enumerate(fams)}
        fig = go.Figure()
        for f in fams:
            g = lb[lb["family"] == f]
            err = g["std"].fillna(0).tolist()
            fig.add_bar(x=g["test_macro_f1"], y=g["system"], name=f, orientation="h", marker_color=color[f],
                        marker_cornerradius=4, error_x=dict(type="data", array=err, visible=any(err), color="#6b7280", thickness=1),
                        text=[f"{v:.3f}" for v in g["test_macro_f1"]], textposition="outside", cliponaxis=False,
                        customdata=np.stack([g["seeds"], g["note"].fillna("")], 1),
                        hovertemplate="%{y}<br>macro-F1 %{x:.4f}<br>seeds: %{customdata[0]}<br>%{customdata[1]}<extra></extra>")
        ui.base_layout(fig, height=30 * len(lb) + 140, legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0), bargap=0.25,
                       xaxis=dict(range=[0, min(1, lb["test_macro_f1"].max() + 0.12)], title="Test macro-F1"))
        fig.update_yaxes(categoryorder="array", categoryarray=lb["system"].tolist())
        ui.show(fig)
        st.caption("Single models are averaged over their seeds (error bar = standard deviation across seeds). "
                   "The ensemble averages three RoBERTa-large models.")
        table = lb.sort_values("test_macro_f1", ascending=False).copy()
        table["std"] = table["std"].map(lambda v: f"{v:.4f}" if pd.notna(v) else "–")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"test_macro_f1": st.column_config.NumberColumn("Test macro-F1", format="%.4f"),
                                    "std": "Std (seeds)",
                                    "system": "System", "family": "Family", "seeds": "Seeds", "note": "Training"})

with tab2:
    st.markdown("These are the models running in this app. Each was converted to ONNX and, where accuracy allowed, "
                "compressed to 8-bit integers so it fits free CPU hosting. A model that lost more than one macro-F1 point "
                "when compressed is kept uncompressed. Every model was re-scored on the full test set after conversion.")
    rows = []
    for k in M["models"]:
        m = M["model_meta"][k]
        rows.append({"Model": m["name"], "Format": m.get("precision", "int8"), "Original macro-F1": m.get("original_test_macro_f1"),
                     "Deployed macro-F1": m.get("test_macro_f1"), "Same prediction as original": m.get("agreement_with_original_pct", np.nan) / 100,
                     "Size (MB)": m.get("size_mb"), "ms per review (CPU)": m.get("cpu_ms_per_review")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Original macro-F1": st.column_config.NumberColumn(format="%.4f"),
                                "Deployed macro-F1": st.column_config.NumberColumn(format="%.4f"),
                                "Same prediction as original": st.column_config.NumberColumn(format="percent")})
    st.caption("The small language models (Qwen3 0.6B/1.7B, SmolLM3 3B) are too large for free CPU hosting, so they "
               "appear only in the leaderboard.")

with tab3:
    pl = engine.result_table("per_label.csv")
    cm = engine.result_table("confusion_matrix.csv")
    best = M["model_meta"][M["best_model"]]["name"]
    if pl is None:
        st.info("No per-label results in the bundle.")
    else:
        st.markdown(f"Per-label results of **{best}** (compressed, as deployed) on the test set.")
        pl = pl.sort_values("f1")
        c1, c2 = st.columns([1, 1.25], gap="large")
        with c1:
            st.markdown("##### F1 per label")
            ui.show(ui.hbar(pl["f1"].values, pl["label"], fmt=".2f", hover="%{y}: F1 %{x:.3f}"))
        with c2:
            st.markdown("##### Precision and recall")
            st.dataframe(pl.sort_values("f1", ascending=False), hide_index=True, width="stretch", height=520,
                         column_config={c: st.column_config.ProgressColumn(c.capitalize(), format="%.2f", min_value=0, max_value=1)
                                        for c in ["precision", "recall", "f1"]} | {"label": "Label", "support": "Test reviews"})
    if cm is not None:
        st.markdown("##### Confusion matrix (share of each true label)")
        z = cm.values / np.maximum(cm.values.sum(1, keepdims=True), 1)
        fig = go.Figure(go.Heatmap(z=z, x=cm.columns, y=cm.index, colorscale=ui.PINK_SCALE, zmin=0, zmax=1,
                                   customdata=cm.values, colorbar=dict(tickformat=".0%"),
                                   hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{z:.1%} (%{customdata} reviews)<extra></extra>"))
        ui.base_layout(fig, height=620)
        fig.update_xaxes(title="Predicted label", tickangle=-40)
        fig.update_yaxes(title="True label", autorange="reversed")
        ui.show(fig)

with tab4:
    at = engine.result_table("attention.csv")
    if at is None or at.empty:
        st.info("No attention results in the bundle.")
    else:
        st.markdown("Standard attention versus memory-efficient attention (FlashAttention-2 on the A100 and L4; PyTorch "
                    "memory-efficient attention on the T4), averaged over seeds.")
        at = at.copy()
        at["kind"] = np.where(at["attention"] == "standard", "Standard attention", "Efficient attention")
        metrics = [(c, t) for c, t in [("peak_train_mem_gb", "Peak training memory (GB)"), ("train_time_s", "Training time (s)"),
                                       ("infer_samples_per_s", "Inference throughput (reviews/s)"), ("test_macro_f1", "Test macro-F1")]
                   if c in at.columns and at[c].notna().any()]
        group = st.segmented_control("Models", list(at["group"].unique()), default=at["group"].unique()[0])
        sub = at[at["group"] == group]
        cols = st.columns(2, gap="large")
        for i, (c, title) in enumerate(metrics):
            if sub[c].isna().all():
                continue
            fig = go.Figure()
            for j, kind in enumerate(["Standard attention", "Efficient attention"]):
                g = sub[sub["kind"] == kind]
                fig.add_bar(x=g["model"], y=g[c], name=kind, marker_color=ui.SERIES[j], marker_cornerradius=4,
                            hovertemplate="%{x}: %{y:.3f}<extra>" + kind + "</extra>")
            ui.base_layout(fig, height=300, barmode="group", bargap=0.3, bargroupgap=0.08,
                           title=dict(text=title, font=dict(size=14)), legend=dict(orientation="h", y=-0.15, x=0))
            with cols[i % 2]:
                ui.show(fig)

ui.footer()
