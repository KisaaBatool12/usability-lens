"""Shared look and feel: styles, header, label badges, cards and chart defaults."""
import base64
import html
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import knowledge

ROSE, ROSE_DEEP, GREY, GREY_LIGHT, INK, INK_2 = "#d6336c", "#a61e4d", "#b8aeb2", "#efe7e9", "#2b2025", "#6b5d63"
BLUE = ROSE                      # main single-series colour of the app
SERIES = ["#d6336c", "#257de0", "#00a383", "#f2a600", "#6a4ce2", "#008a17", "#f47230", "#ec4647"]   # validated order
PINK_SCALE = [[0, "#fdf6f8"], [0.5, "#ee8db1"], [1, "#8f1a43"]]
POSITIVE, NEGATIVE = "#2b8a3e", "#e03131"

def svg_img(svg, cls="", style=""):
    """Streamlit strips inline <svg>, so drawings are embedded as data-URI images."""
    if "xmlns" not in svg:
        svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = base64.b64encode(svg.encode()).decode()
    return f'<img class="{cls}" style="{style}" src="data:image/svg+xml;base64,{data}" alt="">'


LOGO = ('<svg width="30" height="30" viewBox="0 0 30 30"><circle cx="13" cy="13" r="9" fill="#fdeef3" stroke="#d6336c" '
        'stroke-width="2.2"/><path d="M19.5 19.5 L26 26" stroke="#d6336c" stroke-width="3" stroke-linecap="round"/>'
        '<path d="M13 16.6 c-3.6-2.4-4.6-4.2-3.4-5.6 c1-1.1 2.6-0.8 3.4 0.4 c0.8-1.2 2.4-1.5 3.4-0.4 '
        'c1.2 1.4 0.2 3.2-3.4 5.6z" fill="#d6336c"/></svg>')


THESIS_TITLE = ("Mining Software Repositories and Knowledge Extraction for Automated Identification of Usability "
                "Issues in Mobile Applications")


def thesis_info():
    """Thesis details for the cover and footer. Author and supervisor can be set as Streamlit secrets."""
    from app_core.engine import _secret
    author, supervisor = _secret("THESIS_AUTHOR", ""), _secret("THESIS_SUPERVISOR", "")
    parts = [p for p in [author, f"Supervisor: {supervisor}" if supervisor else ""] if p]
    return {"title": THESIS_TITLE, "programme": "MS Software Engineering · FAST-NUCES",
            "author": author, "author_line": " · ".join(parts)}


def footer():
    t = thesis_info()
    who = f"{html.escape(t['author'])} · " if t["author"] else ""
    st.html(f'<div class="ul-footer"><div><b>UsabilityLens</b> · research demonstrator for the MS thesis '
            f'<i>{html.escape(t["title"])}</i></div><div>{who}{html.escape(t["programme"])} · models: fine-tuned '
            f'transformers (ONNX, CPU) · labels: ISO/IEC 9126, ISO/IEC 25010:2023, FURPS+</div></div>')


ASSETS = Path(__file__).resolve().parents[1] / "assets"


def load_css():
    css = (ASSETS / "style.css").read_text()
    st.html(f"<style>{css}</style>")


def header(title, subtitle, eyebrow=None):
    eb = f'<div class="ul-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.html(f'<div class="ul-hero">{eb}<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>')


def ring(value, color):
    """Small hand-made donut showing the model's confidence."""
    r, c = 38, 2 * 3.14159 * 38
    return svg_img(f'<svg width="92" height="92" viewBox="0 0 92 92"><circle cx="46" cy="46" r="{r}" fill="none" stroke="#f4ecee" '
            f'stroke-width="8"/><circle cx="46" cy="46" r="{r}" fill="none" stroke="{color}" stroke-width="8" '
            f'stroke-linecap="round" stroke-dasharray="{c * value:.1f} {c:.1f}" transform="rotate(-90 46 46)"/>'
            f'<text x="46" y="53" text-anchor="middle" font-size="21" font-weight="600" font-family="Georgia, serif" '
                   f'fill="#2b2025">{value:.0%}</text></svg>', "ul-ring")


def badge(label, size="md"):
    t = knowledge.theme_of(label)
    return (f'<span class="ul-badge ul-badge-{size}" style="background:{t["tint"]};border-color:{t["color"]}55">'
            f'<span class="ul-dot" style="background:{t["color"]}"></span>{html.escape(label)}</span>')


def theme_chip(theme):
    t = knowledge.THEMES[theme]
    return f'<span class="ul-chip"><span class="ul-dot" style="background:{t["color"]}"></span>{html.escape(theme)}</span>'


def clip(text, n):
    text = str(text)
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def kpis(items):
    """items: list of (label, value, note)."""
    cells = "".join(f'<div class="ul-kpi"><div class="ul-kpi-label">{html.escape(a)}</div>'
                    f'<div class="ul-kpi-value{" ul-kpi-text" if len(str(b)) > 9 else ""}">{html.escape(str(b))}</div>'
                    f'<div class="ul-kpi-note">{html.escape(c or "")}</div></div>' for a, b, c in items)
    st.html(f'<div class="ul-kpis">{cells}</div>')


def result_card(label, confidence, model_name, tone_name, runner_up=None):
    info = knowledge.info(label)
    t = knowledge.theme_of(label)
    conf_word = "high" if confidence >= 0.75 else "moderate" if confidence >= 0.5 else "low"
    alt = ""
    if runner_up and confidence < 0.6:
        alt = (f'<div class="ul-alt">Also plausible: {badge(runner_up[0], "sm")} '
               f'<span class="ul-muted">{runner_up[1]:.0%}</span></div>')
    tone_txt = {"negative": "Complaint", "positive": "Praise", "mixed": "Neutral or mixed"}[tone_name]
    st.html(f"""
    <div class="ul-result" style="border-left-color:{t['color']}">
      <div class="ul-result-top">
        <div>
          <div class="ul-eyebrow">Predicted usability concern</div>
          <div class="ul-result-label">{html.escape(label)}</div>
          <div class="ul-result-meta">{theme_chip(info['theme'])}<span class="ul-chip">Tone: {tone_txt}</span>
            <span class="ul-chip">Model: {html.escape(model_name)}</span></div>
        </div>
        <div class="ul-conf">
          {ring(confidence, t['color'])}
          <div class="ul-muted">{conf_word} confidence</div>
        </div>
      </div>
      <div class="ul-def">{html.escape(info['definition'])}</div>
      <div class="ul-std"><b>Standards:</b> {html.escape(info['standards'])}</div>
      {alt}
    </div>""")


def recommendation_block(label, tone_name):
    info = knowledge.info(label)
    t = knowledge.theme_of(label)
    if label == "No Concern":
        title, items = "Where this review belongs", info["actions"]
    elif tone_name == "positive":
        title, items = "Strength to maintain", [info["keep"]] + [f"When changing this area: {info['actions'][0][0].lower()}{info['actions'][0][1:]}"]
    else:
        title, items = "Recommended actions", info["actions"]
    lis = "".join(f'<li><span class="ul-step" style="background:{t["color"]}">{i}</span><span>{html.escape(a)}</span></li>'
                  for i, a in enumerate(items, 1))
    extra = ""
    if label != "No Concern":
        extra = (f'<div class="ul-rec-foot"><div><b>Why it matters</b><br>{html.escape(info["impact"])}</div>'
                 f'<div><b>How to check the fix</b><br>{html.escape(info["metric"])}</div>'
                 f'<div><b>Related heuristic</b><br>{html.escape(info["heuristic"])}</div></div>')
    st.html(f'<div class="ul-card"><div class="ul-card-title">{title}</div><ol class="ul-steps">{lis}</ol>{extra}</div>')


def highlight(tokens, scores):
    top = max(scores.max(), 1e-9)
    parts = []
    for tok, s in zip(tokens, scores):
        if tok.isspace():
            parts.append(tok)
        elif s > 0.02 * top and s > 0:
            a = min(1.0, s / top)
            parts.append(f'<mark style="background:rgba(240,101,149,{0.14 + 0.5 * a:.2f})" title="removing this word lowers '
                         f'the label probability by {s:.1%}">{html.escape(tok)}</mark>')
        else:
            parts.append(html.escape(tok))
    st.html(f'<div class="ul-highlight">{"".join(parts)}</div>')


def base_layout(fig, height=None, **kw):
    kw.setdefault("margin", dict(l=10, r=10, t=30, b=10))
    fig.update_layout(template="plotly_white", font=dict(family="DM Sans, system-ui, sans-serif", size=13, color=INK),
                      height=height, hoverlabel=dict(bgcolor="white"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", **kw)
    fig.update_xaxes(gridcolor="#f1eaec", zeroline=False, linecolor="#e2d7da")
    fig.update_yaxes(gridcolor="#f1eaec", zeroline=False, linecolor="#e2d7da")
    return fig


def prob_chart(probs, labels, top_n=6):
    order = np.argsort(-probs)[:top_n][::-1]
    colors = [ROSE if i == order[-1] else GREY_LIGHT for i in order]
    fig = go.Figure(go.Bar(x=probs[order], y=[labels[i] for i in order], orientation="h", marker_color=colors,
                           marker_cornerradius=4, text=[f"{probs[i]:.0%}" for i in order], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    base_layout(fig, height=40 * top_n + 30, xaxis=dict(range=[0, 1.12], tickformat=".0%", showgrid=False, visible=False),
                bargap=0.35)
    return fig


def hbar(values, names, height=None, fmt=".0f", color=BLUE, hover="%{y}: %{x}"):
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=color, marker_cornerradius=4,
                           text=[format(v, fmt) for v in values], textposition="outside", cliponaxis=False,
                           hovertemplate=hover + "<extra></extra>"))
    base_layout(fig, height=height or 28 * len(names) + 40, bargap=0.3, margin=dict(l=10, r=40, t=10, b=10))
    fig.update_xaxes(visible=False, range=[0, max(values) * 1.15 if len(values) else 1])
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
