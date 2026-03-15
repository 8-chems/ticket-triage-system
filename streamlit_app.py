"""
Streamlit Dashboard — Live ticket triage monitor.
Reads triaged tickets from the Kafka output topic in real-time.

Visualizations:
  - KPI metrics row
  - Category bar chart + priority donut
  - Sentiment distribution + frustration heatmap
  - Churn risk gauge
  - Incremental model learning curve
  - LangChain chain breakdown per ticket
  - Live feed with full ticket details

Run:
    streamlit run streamlit_app.py
"""
import json
import time
import threading
import queue
import uuid
import numpy as np
from datetime import datetime
from collections import deque

import httpx
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from confluent_kafka import Consumer, KafkaError

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TicketIQ — Triage Dashboard",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #f7f6f2; }
.block-container { padding: 1.5rem 2rem 3rem; }

[data-testid="metric-container"] {
    background: white; border: 1px solid #e5e4df;
    border-radius: 14px; padding: 1.1rem 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,.04);
}
[data-testid="metric-container"] label {
    color: #9a9a90 !important; font-size: 11px !important;
    text-transform: uppercase; letter-spacing: .07em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif; font-size: 30px !important; font-weight: 800 !important;
}
[data-testid="stSidebar"] { background: white; border-right: 1px solid #e5e4df; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; color: #1a1a18 !important; }

.tag { display:inline-block; padding:3px 11px; border-radius:100px; font-size:11px;
       font-family:'JetBrains Mono',monospace; font-weight:500; }
.tag-billing    { background:#f5f3ff; color:#7c3aed; }
.tag-technical  { background:#eff6ff; color:#1d4ed8; }
.tag-abuse      { background:#fff1f2; color:#be123c; }
.tag-feature_request { background:#f0fdf4; color:#15803d; }
.tag-urgent     { background:#fff7ed; color:#c2410c; }
.tag-general    { background:#f8fafc; color:#475569; }
.tag-p1 { background:#fff1f2; color:#be123c; }
.tag-p2 { background:#fffbeb; color:#b45309; }
.tag-p3 { background:#f0fdf4; color:#15803d; }
.tag-positive   { background:#f0fdf4; color:#15803d; }
.tag-neutral    { background:#f8fafc; color:#475569; }
.tag-frustrated { background:#fff7ed; color:#c2410c; }
.tag-angry      { background:#fff1f2; color:#be123c; }

.ticket-card {
    background: white; border: 1px solid #e5e4df; border-radius: 14px;
    padding: 16px 20px; margin-bottom: 12px;
    border-left: 4px solid transparent;
    box-shadow: 0 1px 3px rgba(0,0,0,.04);
    transition: box-shadow .15s;
}
.ticket-card.escalated { border-left-color: #be123c; }
.ticket-card.auto      { border-left-color: #15803d; }
.ticket-card.frustrated { border-left-color: #c2410c; }

.reply-box {
    background: #f7f6f2; border-radius: 8px; padding: 12px 14px;
    font-size: 13px; line-height: 1.65; margin-top: 10px; color: #1a1a18;
    border-left: 3px solid #d4d3cc; font-style: italic;
}
.chain-badge {
    display:inline-block; padding:2px 8px; border-radius:6px; font-size:10px;
    font-family:'JetBrains Mono',monospace; margin-right:4px; margin-bottom:4px;
    background:#f0f0ea; color:#4a4a42; border: 1px solid #e0dfd8;
}
.frustration-bar {
    height: 6px; border-radius: 3px; background: #e5e4df; overflow: hidden; margin-top: 4px;
}
.frustration-fill { height: 100%; border-radius: 3px; }
.stButton button {
    background: #1a1a18 !important; color: white !important;
    font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
    border: none !important; border-radius: 8px !important;
    padding: .5rem 1.2rem !important;
}
.stTextInput input, .stTextArea textarea {
    border: 1px solid #e5e4df !important; border-radius: 8px !important;
    background: #fafaf8 !important; font-family: 'Inter', sans-serif !important;
}
.section-title {
    font-family: 'Syne', sans-serif; font-weight: 700; font-size: 15px;
    color: #1a1a18; margin-bottom: 12px; padding-bottom: 6px;
    border-bottom: 1px solid #e5e4df;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ───────────────────────────────────────────────────────────
for key, default in [
    ("tickets", deque(maxlen=500)),
    ("kafka_queue", queue.Queue(maxsize=1000)),
    ("consumer_started", False),
    ("manual_results", []),
    ("model_curve", deque(maxlen=100)),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Kafka consumer thread ───────────────────────────────────────────────────
def kafka_consumer_thread(q, bootstrap, topic, group, sasl_user="", sasl_pass=""):
    cfg = {
        "bootstrap.servers": bootstrap,
        "group.id": group,
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
    }
    if sasl_user and sasl_pass:
        cfg.update({
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "PLAIN",
            "sasl.username": sasl_user,
            "sasl.password": sasl_pass,
        })
    c = Consumer(cfg)
    c.subscribe([topic])
    while True:
        msg = c.poll(0.5)
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() != KafkaError._PARTITION_EOF:
                break
            continue
        try:
            data = json.loads(msg.value().decode())
            if not q.full():
                q.put_nowait(data)
        except Exception:
            pass
    c.close()


def start_consumer(bootstrap, topic, group, sasl_user="", sasl_pass=""):
    if not st.session_state.consumer_started:
        threading.Thread(
            target=kafka_consumer_thread,
            args=(st.session_state.kafka_queue, bootstrap, topic, group, sasl_user, sasl_pass),
            daemon=True,
        ).start()
        st.session_state.consumer_started = True


def drain_queue():
    n = 0
    while not st.session_state.kafka_queue.empty() and n < 50:
        try:
            t = st.session_state.kafka_queue.get_nowait()
            st.session_state.tickets.appendleft(t)
            if "model_samples" in t:
                st.session_state.model_curve.appendleft(t["model_samples"])
            n += 1
        except queue.Empty:
            break
    return n


# ── Helpers ─────────────────────────────────────────────────────────────────
CAT_COLORS = {
    "billing": "#7c3aed",
    "technical": "#1d4ed8",
    "abuse": "#be123c",
    "feature_request": "#15803d",
    "urgent": "#c2410c",
    "general": "#475569",
}
SENT_COLORS = {
    "positive": "#15803d",
    "neutral": "#475569",
    "frustrated": "#c2410c",
    "angry": "#be123c",
}
CHURN_COLORS = {
    "low": "#15803d",
    "medium": "#b45309",
    "high": "#be123c",
}


def frustration_color(score: int) -> str:
    if score <= 3:
        return "#15803d"
    if score <= 6:
        return "#c2410c"
    return "#be123c"


def render_ticket_card(t: dict, show_full_reply: bool = False) -> str:
    """Build an HTML ticket card string with all variables pre-computed to avoid f-string issues."""
    cat = t.get("category", "general")
    pri = t.get("priority", "P3")
    pri_lower = pri.lower()
    esc = t.get("escalated", False)
    sentiment = t.get("sentiment", "neutral")
    frustration = int(t.get("frustration_score", 0))
    churn = t.get("churn_risk", "low")
    ticket_id = t.get("ticket_id", "")
    subject = t.get("subject", "")[:80]
    body_raw = t.get("body", "")
    body_preview = body_raw[:100]
    body_ellipsis = "…" if len(body_raw) > 100 else ""
    cat_display = cat.replace("_", " ")
    ts = (t.get("timestamp", "")[:19] or "").replace("T", " ")
    conf_pct = round(t.get("confidence", 0) * 100)
    reasoning = t.get("reasoning", "")
    suggested_action = t.get("suggested_action", "")
    eta = t.get("estimated_resolution_time", "")
    urgency_signals = ", ".join(t.get("urgency_signals", [])) or "none"
    escalation_reason = t.get("escalation_reason", "")
    auto_reply_raw = t.get("auto_reply", "")

    fcolor = frustration_color(frustration)
    churn_color = CHURN_COLORS.get(churn, "#475569")
    frustration_width = frustration * 10
    card_cls = "escalated" if esc else ("frustrated" if frustration >= 5 else "auto")

    # Build escalation banner
    escalation_html = ""
    if esc:
        escalation_html = (
            "<div style='color:#be123c;font-size:12px;margin-bottom:8px'>"
            "🚨 <b>Escalated</b> — " + escalation_reason + "</div>"
        )

    # Build escalated badge
    escalated_badge = ""
    if esc:
        escalated_badge = "&nbsp;<span style='font-size:11px;color:#be123c;font-weight:600'>↑ ESCALATED</span>"

    # Build auto-reply box
    reply_html = ""
    if auto_reply_raw and not esc:
        if show_full_reply:
            reply_text = auto_reply_raw
        else:
            reply_text = auto_reply_raw[:200] + ("…" if len(auto_reply_raw) > 200 else "")
        reply_html = '<div class="reply-box">' + reply_text + "</div>"
    elif esc:
        reply_html = '<div class="reply-box"><em>Escalated — routed to human agent.</em></div>'

    # Build extra details (for manual submit result card)
    details_html = ""
    if show_full_reply:
        details_html = (
            "<div style='font-size:11px;color:#9a9a90;margin-top:8px;line-height:1.6'>"
            "<b>Reasoning:</b> " + reasoning + "<br>"
            "<b>Action:</b> " + suggested_action + "<br>"
            "<b>ETA:</b> " + eta + "<br>"
            "<b>Urgency signals:</b> " + urgency_signals + "</div>"
        )

    html = (
        '<div class="ticket-card ' + card_cls + '">'

        # Header row — tags + timestamp
        + '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px">'
        + "<div>"
        + '<span class="tag tag-' + cat + '">' + cat_display + "</span>&nbsp;"
        + '<span class="tag tag-' + pri_lower + '">' + pri + "</span>&nbsp;"
        + '<span class="tag tag-' + sentiment + '">' + sentiment + "</span>"
        + escalated_badge
        + "</div>"
        + (
            '<span style="font-size:10px;color:#9a9a90;font-family:monospace">'
            + ts + " · conf " + str(conf_pct) + "% · churn "
            + '<b style="color:' + churn_color + '">' + churn + "</b></span>"
            if ts else
            '<span style="font-size:11px;color:#9a9a90;font-family:monospace">' + ticket_id + "</span>"
        )
        + "</div>"

        # Escalation banner
        + escalation_html

        # Subject + body (live feed cards)
        + (
            '<div style="font-weight:600;margin-top:8px;font-size:14px">' + subject + "</div>"
            + '<div style="font-size:12px;color:#6b6b60;margin-top:2px">'
            + body_preview + body_ellipsis + "</div>"
            if not show_full_reply else ""
        )

        # Frustration + churn grid (manual result card)
        + (
            "<div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px;margin-top:8px;font-size:12px'>"
            + "<div>"
            + "<span style='color:#9a9a90'>Frustration</span>"
            + '<div class="frustration-bar">'
            + '<div class="frustration-fill" style="width:' + str(frustration_width) + '%;background:' + fcolor + '"></div>'
            + "</div>"
            + '<span style="color:' + fcolor + ';font-weight:600">' + str(frustration) + "/10</span>"
            + "</div>"
            + "<div>"
            + "<span style='color:#9a9a90'>Churn risk</span><br>"
            + '<span style="color:' + churn_color + ';font-weight:600">' + churn.upper() + "</span>"
            + "</div>"
            + "</div>"
            if show_full_reply else
            # Frustration bar (live feed cards — compact)
            "<div style='margin-top:6px'>"
            + '<div class="frustration-bar" style="max-width:120px;display:inline-block;width:120px;vertical-align:middle">'
            + '<div class="frustration-fill" style="width:' + str(frustration_width) + '%;background:' + fcolor + '"></div>'
            + "</div>"
            + '<span style="font-size:11px;color:' + fcolor + ';margin-left:6px">' + str(frustration) + "/10 frustration</span>"
            + "</div>"
        )

        # Chain badges (manual result card only)
        + (
            "<div style='font-size:11px;color:#9a9a90;margin-bottom:6px'>"
            + '<span class="chain-badge">🔵 Sentiment</span>'
            + '<span class="chain-badge">🟣 Classification</span>'
            + '<span class="chain-badge">🟢 Reply</span>'
            + '<span class="chain-badge">🟡 Summary</span>'
            + "</div>"
            if show_full_reply else ""
        )

        # Reply box
        + reply_html

        # Extra details
        + details_html

        + "</div>"
    )
    return html


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎫 TicketIQ")
    st.caption("LLM-Powered Triage Dashboard")
    st.divider()

    st.markdown("#### Kafka")
    bootstrap = st.text_input("Bootstrap Servers", "localhost:9092")
    out_topic = st.text_input("Output Topic", "support-tickets-triaged")
    group_id = st.text_input("Consumer Group", "streamlit-triage")
    with st.expander("SASL / Confluent Cloud"):
        sasl_user = st.text_input("API Key", type="password")
        sasl_pass = st.text_input("API Secret", type="password")
    if st.button("▶ Connect to Kafka"):
        start_consumer(bootstrap, out_topic, group_id, sasl_user, sasl_pass)
        st.success("Consumer started!")

    st.divider()
    api_url = st.text_input("API URL", "http://localhost:8001")
    refresh = st.slider("Auto-refresh (s)", 1, 10, 3)

    st.divider()
    st.markdown("#### LangChain Chains")
    st.markdown(
        "<div style='font-size:12px;color:#6b6b60;line-height:1.7'>"
        "🔵 <b>SentimentChain</b><br>tone · frustration · churn risk<br><br>"
        "🟣 <b>ClassificationChain</b><br>validates category + reasoning<br><br>"
        "🟢 <b>ReplyChain</b><br>personalised auto-reply<br><br>"
        "🟡 <b>SummaryChain</b><br>ops summary · action · ETA"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Drain Kafka queue ────────────────────────────────────────────────────────
new_count = drain_queue()
tickets = list(st.session_state.tickets)
total = len(tickets)
escalated_list = [t for t in tickets if t.get("escalated")]
auto_replied = [t for t in tickets if t.get("auto_reply")]
p1_list = [t for t in tickets if t.get("priority") == "P1"]
high_churn = [t for t in tickets if t.get("churn_risk") == "high"]
avg_conf = round(sum(t.get("confidence", 0) for t in tickets) / max(total, 1) * 100) if total else 0
avg_frustration = round(sum(t.get("frustration_score", 0) for t in tickets) / max(total, 1), 1) if total else 0


# ── Header ───────────────────────────────────────────────────────────────────
col_title, col_status = st.columns([5, 1])
with col_title:
    st.markdown("## TicketIQ — Live Triage Stream")
with col_status:
    if st.session_state.consumer_started:
        st.success("● LIVE")
    else:
        st.warning("○ OFFLINE")

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Tickets", total, delta=("+%d" % new_count) if new_count else None)
k2.metric(
    "Auto-Replied",
    len(auto_replied),
    delta=("%d%%" % round(len(auto_replied) / max(total, 1) * 100)) if total else None,
)
k3.metric("Escalated", len(escalated_list))
k4.metric("High Churn Risk", len(high_churn))
k5.metric("Avg Confidence", ("%d%%" % avg_conf) if total else "—")
k6.metric("Avg Frustration", ("%.1f/10" % avg_frustration) if total else "—")

st.divider()

# ── Charts row ────────────────────────────────────────────────────────────────
ch1, ch2, ch3 = st.columns([2, 1.5, 1.5])

with ch1:
    st.markdown('<div class="section-title">Volume by Category</div>', unsafe_allow_html=True)
    if tickets:
        cat_counts = {}
        for t in tickets:
            c = t.get("category", "unknown")
            cat_counts[c] = cat_counts.get(c, 0) + 1
        df_cat = pd.DataFrame(list(cat_counts.items()), columns=["Category", "Count"])
        fig = px.bar(
            df_cat.sort_values("Count", ascending=True),
            x="Count", y="Category", orientation="h",
            color="Category", color_discrete_map=CAT_COLORS,
            text="Count",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(247,246,242,0.5)",
            font=dict(color="#1a1a18", size=12), height=240,
            margin=dict(l=0, r=20, t=10, b=0), showlegend=False,
            xaxis=dict(gridcolor="#e5e4df", title=""),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data yet.")

with ch2:
    st.markdown('<div class="section-title">Priority Split</div>', unsafe_allow_html=True)
    if tickets:
        pri_counts = {}
        for t in tickets:
            p = t.get("priority", "?")
            pri_counts[p] = pri_counts.get(p, 0) + 1
        fig2 = go.Figure(go.Pie(
            labels=list(pri_counts.keys()),
            values=list(pri_counts.values()),
            hole=0.6,
            marker_colors=["#be123c", "#b45309", "#15803d"],
            textinfo="label+percent",
            textfont=dict(size=12),
        ))
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", height=240,
            margin=dict(l=0, r=0, t=10, b=0),
            font=dict(color="#1a1a18", size=12),
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No data yet.")

with ch3:
    st.markdown('<div class="section-title">Sentiment Distribution</div>', unsafe_allow_html=True)
    if tickets:
        sent_counts = {}
        for t in tickets:
            s = t.get("sentiment", "neutral")
            sent_counts[s] = sent_counts.get(s, 0) + 1
        df_sent = pd.DataFrame(list(sent_counts.items()), columns=["Sentiment", "Count"])
        fig3 = px.bar(
            df_sent.sort_values("Count", ascending=True),
            x="Count", y="Sentiment", orientation="h",
            color="Sentiment",
            color_discrete_map=SENT_COLORS,
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(247,246,242,0.5)",
            font=dict(color="#1a1a18", size=12), height=240,
            margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
            xaxis=dict(gridcolor="#e5e4df", title=""),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No data yet.")

st.divider()

# ── Model learning curve + frustration heatmap ────────────────────────────────
ml1, ml2 = st.columns([1, 1])

with ml1:
    st.markdown('<div class="section-title">📈 Incremental Model — Learning Curve</div>', unsafe_allow_html=True)
    curve = list(st.session_state.model_curve)
    if len(curve) >= 2:
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(
            x=list(range(len(curve))),
            y=curve,
            mode="lines+markers",
            line=dict(color="#7c3aed", width=2),
            marker=dict(size=5, color="#7c3aed"),
            fill="tozeroy",
            fillcolor="rgba(124,58,237,0.08)",
            name="Training samples",
        ))
        fig_curve.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(247,246,242,0.5)",
            font=dict(color="#1a1a18", size=11), height=220,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(gridcolor="#e5e4df", title="Tickets processed"),
            yaxis=dict(gridcolor="#e5e4df", title="Total training samples"),
            showlegend=False,
        )
        st.plotly_chart(fig_curve, use_container_width=True)
        st.caption(
            "Model has learned from **%d** samples via `partial_fit()`. "
            "Updates automatically on high-confidence predictions." % (curve[0] if curve else 0)
        )
    else:
        st.info("Learning curve appears after first tickets arrive.")

with ml2:
    st.markdown('<div class="section-title">🌡 Frustration × Category Heatmap</div>', unsafe_allow_html=True)
    if len(tickets) >= 3:
        cats = ["billing", "technical", "feature_request", "abuse", "urgent", "general"]
        buckets = ["0-3", "4-6", "7-10"]
        matrix = np.zeros((len(cats), len(buckets)))
        for t in tickets:
            cat = t.get("category", "general")
            fs = t.get("frustration_score", 0)
            if cat in cats:
                ci = cats.index(cat)
                bi = 0 if fs <= 3 else (1 if fs <= 6 else 2)
                matrix[ci][bi] += 1

        fig_heat = go.Figure(go.Heatmap(
            z=matrix,
            x=buckets,
            y=cats,
            colorscale=[[0, "#f0fdf4"], [0.5, "#fff7ed"], [1, "#fff1f2"]],
            text=matrix.astype(int),
            texttemplate="%{text}",
            showscale=False,
        ))
        fig_heat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1a1a18", size=11), height=220,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(title="Frustration score bucket"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Heatmap appears after more tickets arrive.")

st.divider()

# ── Submit ticket ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Submit Ticket</div>', unsafe_allow_html=True)
sub_left, sub_right = st.columns([1, 1])

SAMPLES = [
    ("Billed twice", "I was billed twice for my subscription this month. Please refund the duplicate charge."),
    ("App crash", "App crashes every time I open the settings screen. Getting 500 error in console."),
    ("URGENT", "CRITICAL: entire production API is returning 503 errors for 30 minutes. Losing revenue."),
    ("Dark mode?", "It would be really nice if you added a dark mode option to the dashboard."),
]

with sub_left:
    subject = st.text_input("Subject", placeholder="Brief description of your issue", key="inp_subj")
    body = st.text_area("Message", height=90, placeholder="Describe your issue in detail...", key="inp_body")
    user_id_inp = st.text_input("User ID (optional)", placeholder="user_12345", key="inp_user")

    st.markdown("**Quick samples:**")
    qc = st.columns(4)
    for i, (label, _) in enumerate(SAMPLES):
        if qc[i].button(label, key="qs_%d" % i):
            st.session_state["_qs_subj"] = SAMPLES[i][0]
            st.session_state["_qs_body"] = SAMPLES[i][1]
            st.rerun()

    # Apply quick-sample values if set
    if "_qs_subj" in st.session_state:
        subject = st.session_state.pop("_qs_subj")
        body = st.session_state.pop("_qs_body")

    if st.button("🎯 TRIAGE TICKET"):
        try:
            resp = httpx.post(
                "%s/tickets" % api_url,
                json={
                    "subject": subject,
                    "body": body,
                    "user_id": user_id_inp or None,
                    "send_to_kafka": True,
                },
                timeout=25.0,
            )
            result = resp.json()
        except Exception:
            # Local fallback — import lazily to avoid hard dep when API is available
            try:
                from app.incremental_classifier import IncrementalClassifier as IC
                from app.agent import TriageAgent as TA
                clf = IC.load()
                ag = TA()
                cat, pri, conf = clf.predict("%s\n\n%s" % (subject, body))
                ar = ag.process(subject, body, cat, pri)
                result = {
                    "ticket_id": "TKT-%s" % uuid.uuid4().hex[:8].upper(),
                    "subject": subject,
                    "category": ar.get("category", cat),
                    "priority": ar.get("priority", pri),
                    "confidence": conf,
                    "escalated": pri == "P1" or conf < 0.45,
                    "timestamp": datetime.utcnow().isoformat(),
                    **ar,
                }
            except ImportError:
                result = {
                    "ticket_id": "TKT-%s" % uuid.uuid4().hex[:8].upper(),
                    "subject": subject,
                    "body": body,
                    "category": "general",
                    "priority": "P3",
                    "confidence": 0.5,
                    "escalated": False,
                    "sentiment": "neutral",
                    "frustration_score": 0,
                    "churn_risk": "low",
                    "auto_reply": "Thank you for reaching out. We will look into your issue shortly.",
                    "reasoning": "Fallback — API and local classifier both unavailable.",
                    "suggested_action": "Manual review required.",
                    "estimated_resolution_time": "Unknown",
                    "urgency_signals": [],
                    "timestamp": datetime.utcnow().isoformat(),
                }

        st.session_state.manual_results.insert(0, result)
        st.session_state.tickets.appendleft(result)
        if "model_samples" in result:
            st.session_state.model_curve.appendleft(result["model_samples"])
        st.rerun()

with sub_right:
    if st.session_state.manual_results:
        r = st.session_state.manual_results[0]
        st.markdown(render_ticket_card(r, show_full_reply=True), unsafe_allow_html=True)

st.divider()

# ── Live feed ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📡 Live Ticket Feed</div>', unsafe_allow_html=True)
fc1, fc2, fc3 = st.columns([2, 2, 2])
with fc1:
    show_esc = st.checkbox("Escalated only")
with fc2:
    cat_filter = st.selectbox("Category", ["all"] + list(CAT_COLORS.keys()))
with fc3:
    sent_filter = st.selectbox("Sentiment", ["all", "positive", "neutral", "frustrated", "angry"])

feed = tickets
if show_esc:
    feed = [t for t in feed if t.get("escalated")]
if cat_filter != "all":
    feed = [t for t in feed if t.get("category") == cat_filter]
if sent_filter != "all":
    feed = [t for t in feed if t.get("sentiment") == sent_filter]

for t in feed[:12]:
    st.markdown(render_ticket_card(t, show_full_reply=False), unsafe_allow_html=True)

if not feed:
    st.info("No tickets to display. Connect to Kafka or submit one above.")

# ── Model stats footer ────────────────────────────────────────────────────────
if tickets:
    try:
        m = httpx.get("%s/model/stats" % api_url, timeout=3.0).json()
        st.divider()
        st.markdown('<div class="section-title">🤖 Incremental Model Stats</div>', unsafe_allow_html=True)
        ms1, ms2, ms3 = st.columns(3)
        ms1.metric("Total Training Samples", m.get("trained_samples", 0))
        ms2.metric("Rolling Accuracy", "%s%%" % m.get("rolling_accuracy_pct", "—"))
        dist = m.get("category_distribution", {})
        top_cat = max(dist, key=dist.get) if dist else "—"
        ms3.metric("Most Common Category", top_cat)
    except Exception:
        pass

# ── Auto-refresh ──────────────────────────────────────────────────────────────
time.sleep(refresh)
st.rerun()