import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_core import engine, knowledge, ui

M = engine.manifest()
data = engine.reviews()
ui.header("Concerns by app category",
          "Which usability concerns each app category raises most often, based on the expert-validated labels of the "
          "thesis dataset. Use the filters to compare platforms or leave out reviews without a usability concern.",
          eyebrow="Category insights")

if data.empty or "category" not in data or data["category"].isna().all():
    st.info("The model bundle does not include app categories.")
    st.stop()

# ---- filters ----
f1, f2, f3 = st.columns([1.4, 1.2, 1.4], gap="large")
platforms = ["All platforms"] + sorted(data["platform"].dropna().unique()) if "platform" in data else ["All platforms"]
plat = f1.segmented_control("Platform", platforms, default="All platforms", required=True)
measure = f2.segmented_control("Show", ["Share", "Count"], default="Share", required=True,
                               help="Share = percentage of the category's reviews; Count = number of reviews.")
excl = f3.toggle("Leave out No Concern", value=True, help="Shows only reviews that raise a usability concern.")

d = data if plat == "All platforms" else data[data["platform"] == plat]
d = d.dropna(subset=["category"])
if excl:
    d = d[d["label_name"] != "No Concern"]
if d.empty:
    st.warning("No reviews match these filters.")
    st.stop()

ct = pd.crosstab(d["category"], d["label_name"])
ct = ct.loc[ct.sum(1).sort_values(ascending=False).index]
ct = ct[ct.sum(0).sort_values(ascending=False).index]
share = ct.div(ct.sum(1), axis=0)
overall = ct.sum(0) / ct.values.sum()

top_overall = overall.idxmax()
usab_share = (data.dropna(subset=["category"]).assign(u=lambda x: x["label_name"] != "No Concern")
              .pipe(lambda x: x if plat == "All platforms" else x[x["platform"] == plat])
              .groupby("category")["u"].mean())
ui.kpis([
    ("Categories", f"{len(ct)}", f"{int(ct.values.sum()):,} reviews in view"),
    ("Most common concern overall", top_overall, f"{overall.max():.0%} of reviews in view"),
    ("Raises the most concerns", usab_share.idxmax(), f"{usab_share.max():.0%} of its reviews raise a concern"),
    ("Fewest usability issues", usab_share.idxmin(), f"{usab_share.min():.0%} of its reviews raise a concern"),
])

# ---- heatmap ----
st.markdown("#### Category × concern")
z = share.values if measure == "Share" else ct.values
fig = go.Figure(go.Heatmap(
    z=z, x=ct.columns, y=ct.index, colorscale=ui.PINK_SCALE, customdata=np.dstack([ct.values, share.values]),
    colorbar=dict(tickformat=".0%" if measure == "Share" else ",d", title=""),
    hovertemplate="%{y} · %{x}<br>%{customdata[0]} reviews (%{customdata[1]:.0%} of the category)<extra></extra>"))
for i in range(len(ct)):
    j = int(np.argmax(share.values[i]))
    fig.add_annotation(x=ct.columns[j], y=ct.index[i], text="●", showarrow=False, font=dict(color="white", size=9))
ui.base_layout(fig, height=34 * len(ct) + 190)
fig.update_xaxes(tickangle=-35, side="bottom")
fig.update_yaxes(autorange="reversed")
ui.show(fig)
st.caption("Each row is one category; darker cells mean that concern makes up a larger part of the category's reviews. "
           "The white dot marks each category's most raised concern. Hover a cell for the exact numbers.")

# ---- top concerns table ----
st.markdown("#### Top concerns per category")
rows = []
for cat in ct.index:
    s = share.loc[cat].sort_values(ascending=False)
    lift = (share.loc[cat] - overall).sort_values(ascending=False)
    stand = [f"{l} (+{100 * v:.0f} pts)" for l, v in lift.items() if v >= 0.03 and ct.loc[cat, l] >= 5][:2]
    rows.append({"Category": cat, "Reviews": int(ct.loc[cat].sum()),
                 "Most raised concern": s.index[0], "Share": s.iloc[0],
                 "Second": s.index[1] if len(s) > 1 else "–", "Second share": s.iloc[1] if len(s) > 1 else np.nan,
                 "Stands out for (vs. all categories)": ", ".join(stand) if stand else "–"})
tbl = pd.DataFrame(rows)
st.dataframe(tbl, hide_index=True, width="stretch",
             column_config={"Share": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                            "Second share": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
st.caption("'Stands out for' lists concerns that are at least 3 percentage points more common in that category than "
           "across all categories (with at least 5 reviews), i.e. what is typical of the category.")

# ---- one category in detail ----
st.markdown("#### Look at one category")
c1, c2 = st.columns([1, 1.25], gap="large")
with c1:
    cat = st.selectbox("Category", list(ct.index))
    s = share.loc[cat].sort_values()
    o = overall.reindex(s.index)
    fig = go.Figure()
    fig.add_bar(y=s.index, x=o.values, name="All categories", orientation="h", marker_color=ui.GREY_LIGHT,
                marker_cornerradius=4, hovertemplate="%{y}: %{x:.1%} across all categories<extra></extra>")
    fig.add_bar(y=s.index, x=s.values, name=cat, orientation="h", marker_color=ui.ROSE, marker_cornerradius=4,
                hovertemplate="%{y}: %{x:.1%} in " + html.escape(cat) + "<extra></extra>")
    ui.base_layout(fig, height=30 * len(s) + 90, barmode="group", bargap=0.25, bargroupgap=0.05,
                   legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), margin=dict(l=10, r=10, t=40, b=10))
    fig.update_xaxes(tickformat=".0%")
    ui.show(fig)
with c2:
    top3 = share.loc[cat].sort_values(ascending=False).head(3)
    st.markdown(f"**What to work on first in {cat} apps**")
    for lab, v in top3.items():
        info = knowledge.info(lab)
        if lab == "No Concern":
            continue
        with st.expander(f"{lab} · {v:.0%} of reviews", icon=info["icon"]):
            st.markdown(info["definition"])
            st.markdown("\n".join(f"- {a}" for a in info["actions"][:3]))
    ex = d[(d["category"] == cat)]
    by_app = ex.groupby("app")["label_name"].agg(lambda x: x.value_counts().index[0]).rename("Most raised concern")
    n_app = ex.groupby("app").size().rename("Reviews")
    st.markdown("**Apps in this category**")
    st.dataframe(pd.concat([n_app, by_app], axis=1).sort_values("Reviews", ascending=False).reset_index()
                 .rename(columns={"app": "App"}), hide_index=True, width="stretch", height=240)

# ---- platform comparison ----
if "platform" in data and data["platform"].nunique() > 1:
    st.markdown("#### Google Play vs App Store")
    pdx = data.dropna(subset=["category", "platform"])
    if excl:
        pdx = pdx[pdx["label_name"] != "No Concern"]
    pc = pd.crosstab(pdx["label_name"], pdx["platform"], normalize="columns")
    counts = pdx["platform"].value_counts()
    pc = pc.loc[pc.mean(1).sort_values().index]
    fig = go.Figure()
    for k, p in enumerate(pc.columns):
        fig.add_bar(y=pc.index, x=pc[p], name=f"{p} ({counts[p]:,} reviews)", orientation="h", marker_color=ui.SERIES[k],
                    marker_cornerradius=4, hovertemplate="%{y}: %{x:.1%} of " + p + " reviews<extra></extra>")
    ui.base_layout(fig, height=30 * len(pc) + 110, barmode="group", bargap=0.25, bargroupgap=0.05,
                   legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), margin=dict(l=10, r=10, t=40, b=10))
    fig.update_xaxes(tickformat=".0%")
    ui.show(fig)
    st.caption("Shares are within each platform, so platforms of different size can be compared. The App Store sample is "
               "smaller, so its shares are less precise.")

ui.footer()
