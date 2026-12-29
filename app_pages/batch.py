import html
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_core import engine, knowledge, ui

M = engine.manifest()
LABELS = M["labels"]
MAX_ROWS = 3000
ui.header("App usability report",
          "Analyse a collection of reviews from a CSV or Excel file, or select an app or a category from the thesis dataset. Each "
          "review is classified and the usability complaints are summarised as a prioritised action plan.",
          eyebrow="Batch analysis and recommendations")

src = st.radio("Reviews to analyse", ["Upload a file", "Use reviews from the thesis dataset"], horizontal=True)
df = None
if src == "Upload a file":
    up = st.file_uploader("CSV or Excel file with one review per row", type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            df = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
else:
    data = engine.reviews()
    s1, s2 = st.columns([1, 2.2], gap="medium")
    by = s1.selectbox("Analyse by", ["App", "Category"])
    col = "app" if by == "App" else "category"
    options = sorted(data[col].dropna().unique()) if col in data else []
    pick = s2.selectbox(by, options, index=None, placeholder=f"Choose {'an app' if by == 'App' else 'a category'} from the dataset")
    if pick:
        keep_cols = [c for c in ["text", "app", "category", "platform"] if c in data.columns]
        df = data[data[col] == pick][keep_cols].rename(columns={"text": "review"}).reset_index(drop=True)
        plat_txt = ""
        if "platform" in df:
            plat_txt = " · " + " · ".join(f"{p}: {n}" for p, n in df["platform"].value_counts().items())
        extra = f" from {df['app'].nunique()} apps" if by == "Category" and "app" in df else ""
        st.caption(f"{len(df):,} reviews of {pick}{extra}{plat_txt}. The model labels them from scratch; the experts' "
                   "labels are not used here.")

if df is not None and len(df):
    cols = list(df.columns)
    guess = next((c for c in cols if str(c).lower() in ("review", "reviews", "text", "content", "comment", "body")), cols[0])
    if src != "Upload a file":           # thesis dataset: the columns are known, no need to ask
        text_col = "review"
        plat_col = "platform" if "platform" in cols else "(none)"
        group_col = "app" if by == "Category" else "(none)"
    else:
        c1, c2, c3 = st.columns(3)
        text_col = c1.selectbox("Column with the review text", cols, index=cols.index(guess))
        plat_guess = next((c for c in cols if any(k in str(c).lower() for k in ("platform", "store", "source"))), None)
        plat_col = c2.selectbox("Platform column (Google Play / App Store)", ["(none)"] + cols,
                                index=(cols.index(plat_guess) + 1) if plat_guess and plat_guess != text_col else 0,
                                help="Optional. Adds a comparison of concerns per platform to the report.")
        app_guess = next((c for c in cols if "app" in str(c).lower() and c != plat_col), None)
        group_col = c3.selectbox("Optional: column to compare groups (e.g. app or version)", ["(none)"] + cols,
                                 index=(cols.index(app_guess) + 1) if app_guess and app_guess != text_col else 0)
    texts = df[text_col].fillna("").astype(str).str.strip()
    keep = texts.str.len() > 0
    if (~keep).sum():
        st.caption(f"{(~keep).sum()} empty rows skipped.")
    df, texts = df[keep].reset_index(drop=True), texts[keep].reset_index(drop=True)
    if len(df) > MAX_ROWS:
        st.warning(f"The free hosting tier is slow for large files: the first {MAX_ROWS:,} of {len(df):,} reviews will be analysed.")
        df, texts = df.iloc[:MAX_ROWS], texts.iloc[:MAX_ROWS]
    meta = M["model_meta"][st.session_state.model_key]
    est = len(df) / max(meta.get("cpu_reviews_per_sec_batched", 20), 1)
    st.caption(f"{len(df):,} reviews · model {meta['name']} · estimated time ≈ {max(est, 1):.0f} s on the hosting CPU "
               "(a smaller model in the sidebar is faster).")

    if st.button("Analyse reviews", type="primary", icon=":material/play_arrow:"):
        model = engine.get_model(st.session_state.model_key)
        bar = st.progress(0.0, text="Labelling reviews…")
        probs, t0, step = [], time.time(), 64
        for i in range(0, len(texts), step):
            probs.append(model.predict_proba(texts.iloc[i:i + step].tolist()))
            bar.progress(min(1.0, (i + step) / len(texts)), text=f"Labelling reviews… {min(i + step, len(texts)):,}/{len(texts):,}")
        bar.empty()
        P = np.concatenate(probs)
        out = df.copy()
        out["predicted_label"] = [LABELS[i] for i in P.argmax(1)]
        out["confidence"] = P.max(1).round(4)
        out["tone"] = [engine.tone(t)[0] for t in texts]
        if plat_col != "(none)":
            out[plat_col] = (out[plat_col].fillna("unknown").astype(str).str.strip()
                             .replace({"google_play": "Google Play", "app_store": "App Store", "android": "Google Play",
                                       "ios": "App Store", "Android": "Google Play", "iOS": "App Store"}))
        st.session_state.batch = {"out": out, "text_col": text_col, "group_col": group_col, "plat_col": plat_col,
                                  "model": meta["name"], "secs": time.time() - t0}

res = st.session_state.get("batch")
if res is not None:
    out, text_col, group_col = res["out"], res["text_col"], res["group_col"]
    plat_col = res.get("plat_col", "(none)")
    has_plat = plat_col != "(none)" and plat_col in out.columns
    if text_col not in out.columns:
        st.stop()
    usab = out[out["predicted_label"] != "No Concern"]
    complaints = usab[usab["tone"] != "positive"]
    counts = out["predicted_label"].value_counts()
    st.divider()
    st.subheader("Results")

    # ---- prioritised action plan ----
    plan = []
    for lab, g in complaints.groupby("predicted_label"):
        info = knowledge.info(lab)
        plan.append({"label": lab, "complaints": len(g), "share": len(g) / max(len(complaints), 1),
                     "severity": info["severity"], "confidence": g["confidence"].mean(),
                     "priority": len(g) * info["severity"] * g["confidence"].mean()})
    plan = pd.DataFrame(plan).sort_values("priority", ascending=False) if plan else pd.DataFrame()
    top_c = usab["predicted_label"].value_counts()
    ui.kpis([
        ("Reviews analysed", f"{len(out):,}", (f"in {res['secs']:.0f} s" if res["secs"] >= 1 else "in under 1 s") + f" with {res['model']}"),
        ("Raise a usability concern", f"{len(usab) / max(len(out), 1):.0%}", f"{len(usab):,} reviews"),
        ("Usability complaints", f"{len(complaints):,}", "negative or mixed tone"),
        ("Most mentioned concern", top_c.index[0] if len(top_c) else "–",
         f"{top_c.iloc[0]:,} reviews, praise included" if len(top_c) else ""),
        ("Top priority to fix", plan.iloc[0]["label"] if len(plan) else "–",
         f"{int(plan.iloc[0]['complaints']):,} complaints" if len(plan) else "no complaints"),
    ])
    st.markdown("#### Prioritised action plan")
    st.caption("Ranked by complaints only: number of complaints × severity of the concern (3 = blocks tasks or loses data, "
               "1.5 = look and feel) × mean model confidence. Reviews praising an aspect are not work items, so a concern "
               "that is mentioned often but mostly praised can rank lower.")
    if plan.empty:
        st.success("No usability complaints found in these reviews.")
    else:
        top_p = plan["priority"].max()
        for rank, r in enumerate(plan.itertuples(), 1):
            info = knowledge.info(r.label)
            level = "High" if r.priority >= 0.5 * top_p else "Medium" if r.priority >= 0.2 * top_p else "Low"
            mentions = int((usab["predicted_label"] == r.label).sum())
            with st.expander(f"{rank}. {r.label} — {r.complaints} complaint{'s' if r.complaints != 1 else ''} ({r.share:.0%}) "
                             f"of {mentions} mentions · {level} priority",
                             expanded=rank <= 2, icon=info["icon"]):
                a, b = st.columns([1.4, 1], gap="large")
                with a:
                    st.html(ui.badge(r.label) + f' <span class="ul-muted">{html.escape(info["definition"])}</span>')
                    st.markdown("**Recommended actions**\n" + "\n".join(f"1. {x}" for x in info["actions"]))
                    st.markdown(f"**How to check the fix:** {info['metric']}")
                    if has_plat:
                        split = complaints[complaints["predicted_label"] == r.label][plat_col].value_counts()
                        st.markdown("**Complaints by platform:** " + " · ".join(f"{p} {n}" for p, n in split.items()))
                with b:
                    st.markdown("**Example reviews**")
                    ex = complaints[complaints["predicted_label"] == r.label].sort_values("confidence", ascending=False)
                    for t in ex[text_col].head(3):
                        st.html(f'<div class="ul-sim"><div class="ul-sim-text">{html.escape(ui.clip(t, 300))}</div></div>')

    strengths = usab[usab["tone"] == "positive"]["predicted_label"].value_counts()
    if len(strengths):
        st.markdown("#### Strengths users praise")
        st.html(" ".join(f'{ui.badge(l, "sm")} <span class="ul-muted">{n}</span>&nbsp;&nbsp;' for l, n in strengths.head(6).items()))

    # ---- platform comparison ----
    if has_plat:
        st.markdown("#### By platform")
        prow = []
        for p, g in out.groupby(plat_col):
            gu = g[g["predicted_label"] != "No Concern"]
            gc = gu[gu["tone"] != "positive"]
            pri = (gc.groupby("predicted_label")["confidence"].agg(["size", "mean"])
                   .assign(p=lambda x: x["size"] * x["mean"] * [knowledge.info(l)["severity"] for l in x.index]))
            top_fix = pri["p"].idxmax() if len(pri) else "–"
            prow.append({"Platform": p, "Reviews": len(g), "Raise a usability concern": len(gu) / max(len(g), 1),
                         "Usability complaints": len(gc),
                         "Most mentioned concern": gu["predicted_label"].value_counts().index[0] if len(gu) else "–",
                         "Top priority to fix": top_fix})
        st.dataframe(pd.DataFrame(prow), hide_index=True, width="stretch",
                     column_config={"Raise a usability concern": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        if out[plat_col].nunique() > 1:
            pc = pd.crosstab(usab["predicted_label"], usab[plat_col], normalize="columns")
            pc = pc.loc[pc.mean(1).sort_values().index]
            fig = go.Figure()
            for k, p in enumerate(pc.columns):
                fig.add_bar(y=pc.index, x=pc[p], name=str(p), orientation="h", marker_color=ui.SERIES[k % len(ui.SERIES)],
                            marker_cornerradius=4, hovertemplate="%{y}: %{x:.1%} of " + str(p) + " usability reviews<extra></extra>")
            ui.base_layout(fig, height=30 * len(pc) + 110, barmode="group", bargap=0.25, bargroupgap=0.05,
                           legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), margin=dict(l=10, r=10, t=40, b=10))
            fig.update_xaxes(tickformat=".0%")
            ui.show(fig)
            st.caption("Share of each platform's usability reviews per concern, so platforms with different numbers of "
                       "reviews can be compared.")

    # ---- charts ----
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Label distribution")
        s = counts.sort_values()
        ui.show(ui.hbar(s.values, s.index, hover="%{y}: %{x} reviews"))
    with c2:
        st.markdown("#### Tone of usability reviews")
        tn = usab.groupby(["predicted_label", "tone"]).size().unstack(fill_value=0).reindex(columns=["negative", "mixed", "positive"], fill_value=0)
        tn = tn.loc[tn.sum(1).sort_values().index]
        fig = go.Figure()
        for name, col in [("negative", ui.NEGATIVE), ("mixed", ui.GREY), ("positive", ui.POSITIVE)]:
            fig.add_bar(y=tn.index, x=tn[name], name=name.capitalize(), orientation="h", marker_color=col,
                        marker_line=dict(color="white", width=2), hovertemplate="%{y}: %{x} " + name + "<extra></extra>")
        ui.base_layout(fig, height=28 * len(tn) + 90, barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), margin=dict(l=10, r=10, t=50, b=10))
        ui.show(fig)

    if group_col != "(none)" and group_col in out.columns and out[group_col].nunique() > 1:
        st.markdown(f"#### Concerns by {group_col}")
        groups = out[group_col].value_counts().head(15).index
        ct = pd.crosstab(out[out[group_col].isin(groups)][group_col], out["predicted_label"], normalize="index")
        ct = ct[[c for c in ct.columns if c != "No Concern"] + (["No Concern"] if "No Concern" in ct.columns else [])]
        fig = go.Figure(go.Heatmap(z=ct.values, x=ct.columns, y=ct.index.astype(str), colorscale=ui.PINK_SCALE,
                                   hovertemplate="%{y} · %{x}: %{z:.0%} of reviews<extra></extra>", colorbar=dict(tickformat=".0%")))
        ui.base_layout(fig, height=30 * len(ct) + 160)
        fig.update_xaxes(tickangle=-35)
        ui.show(fig)
        st.caption("Each row shows how that group's reviews split across labels (rows add up to 100%).")

    # ---- downloads ----
    st.markdown("#### Download")
    report = [f"# Usability report\n\nModel: {res['model']} · {len(out):,} reviews · "
              f"{len(usab) / max(len(out), 1):.0%} raise a usability concern\n\n## Prioritised actions\n"]
    for rank, r in enumerate(plan.itertuples() if not plan.empty else [], 1):
        report.append(f"### {rank}. {r.label} ({r.complaints} complaints, {r.share:.0%})\n" +
                      "\n".join(f"- {x}" for x in knowledge.info(r.label)["actions"]) + "\n")
    report.append("\n## Label distribution\n" + "\n".join(f"- {l}: {n}" for l, n in counts.items()))
    if has_plat:
        report.append("\n## Reviews per platform\n" + "\n".join(f"- {p}: {n}" for p, n in out[plat_col].value_counts().items()))
    d1, d2 = st.columns(2)
    d1.download_button("Labelled reviews (CSV)", out.to_csv(index=False).encode("utf-8"), "labelled_reviews.csv",
                       "text/csv", icon=":material/download:", width="stretch")
    d2.download_button("Action plan (Markdown)", "\n".join(report).encode("utf-8"), "usability_action_plan.md",
                       "text/markdown", icon=":material/description:", width="stretch")
    with st.expander("All labelled reviews"):
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})

ui.footer()
