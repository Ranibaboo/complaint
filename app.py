"""
app.py - Streamlit Web Interface for Complaint Auto-Routing System
Professional enterprise-grade UI — dark theme, refined, precise
"""

import sys
import os
import json
from pathlib import Path

import streamlit as st
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Complaint Auto-Routing System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

    :root {
        --bg-base:    #0D1117;
        --bg-surface: #161B22;
        --bg-raised:  #1C2330;
        --bg-hover:   #222B38;
        --bg-input:   #0D1117;
        --border:     #2A3441;
        --border-mid: #374151;
        --border-foc: #4D6A8A;
        --txt-1:      #E6EDF3;
        --txt-2:      #8B949E;
        --txt-3:      #526070;
        --txt-4:      #3D4F61;
        --blue:       #3B82F6;
        --blue-d:     rgba(59,130,246,0.12);
        --blue-m:     rgba(59,130,246,0.22);
        --green:      #22C55E;
        --green-d:    rgba(34,197,94,0.12);
        --amber:      #F59E0B;
        --amber-d:    rgba(245,158,11,0.12);
        --red:        #EF4444;
        --red-d:      rgba(239,68,68,0.12);
        --font-ui:    'IBM Plex Sans', -apple-system, sans-serif;
        --font-mono:  'IBM Plex Mono', 'Courier New', monospace;
        --r-xs: 4px; --r-sm: 6px; --r-md: 9px; --r-lg: 13px;
        --sh-sm: 0 1px 2px rgba(0,0,0,0.4);
        --sh-md: 0 2px 8px rgba(0,0,0,0.5), 0 1px 2px rgba(0,0,0,0.4);
    }

    *, *::before, *::after { font-family: var(--font-ui) !important; box-sizing: border-box; }

    html, body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main {
        background: var(--bg-base) !important;
        color: var(--txt-1) !important;
    }

    /* Hide Streamlit chrome */
    #MainMenu, footer, .stDeployButton,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    header[data-testid="stHeader"] {
        display: none !important;
        visibility: hidden !important;
    }

    .block-container { padding: 0 !important; max-width: 100% !important; }

    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: var(--bg-base); }
    ::-webkit-scrollbar-thumb { background: var(--border-mid); border-radius: 6px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--border-foc); }

    /* ── TOP BAR ── */
    .topbar {
        background: var(--bg-surface);
        border-bottom: 1px solid var(--border);
        height: 50px;
        padding: 0 24px;
        display: flex;
        align-items: center;
        gap: 16px;
        position: sticky;
        top: 0;
        z-index: 200;
    }
    .topbar-mark {
        width: 26px; height: 26px;
        background: var(--blue);
        border-radius: var(--r-xs);
        display: flex; align-items: center; justify-content: center;
        font-size: 12px; font-weight: 700; color: #fff;
        font-family: var(--font-mono) !important;
    }
    .topbar-name { font-size: 13px; font-weight: 700; color: var(--txt-1); letter-spacing: -.01em; }
    .topbar-div  { width: 1px; height: 18px; background: var(--border); }
    .topbar-crumb { font-size: 12px; color: var(--txt-3); font-family: var(--font-mono) !important; }
    .topbar-space { flex: 1; }
    .topbar-pill {
        display: flex; align-items: center; gap: 6px;
        background: var(--green-d);
        border: 1px solid rgba(34,197,94,0.22);
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 11px; font-weight: 600; color: var(--green);
        font-family: var(--font-mono) !important;
    }
    .topbar-pulse {
        width: 6px; height: 6px;
        background: var(--green);
        border-radius: 50%;
        animation: pulse-dot 2.5s ease-in-out infinite;
    }
    @keyframes pulse-dot {
        0%,100% { opacity:1; box-shadow:0 0 0 0 rgba(34,197,94,0.4); }
        50%      { opacity:.7; box-shadow:0 0 0 4px rgba(34,197,94,0); }
    }

    /* ── PAGE BODY ── */
    .page-body { padding: 28px 32px 48px; max-width: 1180px; margin: 0 auto; }

    .page-title { margin-bottom: 24px; padding-bottom: 20px; border-bottom: 1px solid var(--border); }
    .page-title h1 { font-size: 20px; font-weight: 600; color: var(--txt-1); margin: 0 0 5px; letter-spacing: -.02em; }
    .page-title p  { font-size: 13px; color: var(--txt-2); margin: 0; line-height: 1.5; }

    /* ── CARD ── */
    .card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--r-lg);
        padding: 22px 24px;
        margin-bottom: 16px;
        box-shadow: var(--sh-sm);
    }
    .card-label {
        font-size: 10px; font-weight: 700; letter-spacing: .10em;
        text-transform: uppercase; color: var(--txt-3);
        margin-bottom: 16px;
        display: flex; align-items: center; gap: 10px;
    }
    .card-label::after { content:''; flex:1; height:1px; background:var(--border); }

    /* ── RADIO ── */
    .stRadio > label { display: none !important; }
    .stRadio > div {
        display: flex !important;
        flex-direction: row !important;
        gap: 6px !important;
        flex-wrap: wrap !important;
        background: transparent !important;
        padding: 0 !important;
    }
    .stRadio > div > label {
        background: var(--bg-raised) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--r-sm) !important;
        padding: 7px 18px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        color: var(--txt-2) !important;
        cursor: pointer !important;
        transition: all .15s ease !important;
        display: flex !important;
        align-items: center !important;
        margin: 0 !important;
    }
    /* Hide the radio dot */
    .stRadio > div > label > div:first-child,
    .stRadio > div > label input[type="radio"] {
        display: none !important;
        width: 0 !important; height: 0 !important;
        margin: 0 !important; padding: 0 !important;
    }
    .stRadio > div > label > div:last-child { margin: 0 !important; padding: 0 !important; }
    .stRadio > div > label:hover {
        border-color: var(--border-foc) !important;
        color: var(--txt-1) !important;
        background: var(--bg-hover) !important;
    }
    .stRadio > div > label:has(input:checked) {
        background: var(--blue) !important;
        border-color: var(--blue) !important;
        color: #FFFFFF !important;
    }
    .stRadio input[type="radio"] { display: none !important; }

    /* ── TEXT AREA ── */
    .stTextArea textarea {
        background: var(--bg-input) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--r-md) !important;
        color: var(--txt-1) !important;
        font-size: 14px !important;
        line-height: 1.65 !important;
        padding: 13px 15px !important;
        transition: border-color .15s, box-shadow .15s !important;
        resize: vertical !important;
    }
    .stTextArea textarea:focus {
        border-color: var(--blue) !important;
        box-shadow: 0 0 0 3px var(--blue-d) !important;
        outline: none !important;
    }
    .stTextArea textarea::placeholder { color: var(--txt-4) !important; }
    label[data-testid="stWidgetLabel"] > div > p {
        font-size: 11px !important; font-weight: 700 !important;
        color: var(--txt-3) !important; text-transform: uppercase !important;
        letter-spacing: .08em !important;
    }

    /* ── BUTTONS ── */
    .stButton > button {
        background: var(--blue) !important;
        color: #fff !important;
        border: 1px solid var(--blue) !important;
        border-radius: var(--r-sm) !important;
        padding: 9px 20px !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        letter-spacing: .02em !important;
        transition: all .15s !important;
        box-shadow: 0 1px 3px rgba(59,130,246,.3) !important;
        white-space: nowrap !important;
    }
    .stButton > button:hover {
        background: #2563EB !important;
        border-color: #2563EB !important;
        box-shadow: 0 2px 8px rgba(59,130,246,.4) !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button:active { transform: translateY(0) !important; }
    .btn-ghost .stButton > button {
        background: transparent !important;
        color: var(--txt-2) !important;
        border: 1px solid var(--border-mid) !important;
        box-shadow: none !important;
    }
    .btn-ghost .stButton > button:hover {
        color: var(--txt-1) !important;
        border-color: var(--border-foc) !important;
        background: var(--bg-raised) !important;
        transform: none !important;
        box-shadow: none !important;
    }

    /* ── KPI STRIP ── */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-bottom: 20px;
    }
    @media (max-width:900px) { .kpi-grid { grid-template-columns: repeat(2,1fr); } }
    .kpi {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--r-lg);
        padding: 16px 18px 14px;
        position: relative;
        overflow: hidden;
        box-shadow: var(--sh-sm);
    }
    .kpi::after {
        content:''; position:absolute;
        top:0; left:0; right:0; height:2px;
        background: var(--border-mid);
        border-radius: var(--r-lg) var(--r-lg) 0 0;
    }
    .kpi.kpi-blue::after  { background: var(--blue); }
    .kpi.kpi-red::after   { background: var(--red); }
    .kpi.kpi-amber::after { background: var(--amber); }
    .kpi.kpi-green::after { background: var(--green); }
    .kpi-label { font-size:10px; font-weight:700; letter-spacing:.10em; text-transform:uppercase; color:var(--txt-3); margin-bottom:9px; }
    .kpi-val   { font-size:20px; font-weight:600; color:var(--txt-1); line-height:1; font-family:var(--font-mono) !important; }
    .kpi-sub   { font-size:11px; color:var(--txt-3); margin-top:5px; font-family:var(--font-mono) !important; }

    /* ── TAGS ── */
    .tag {
        display:inline-flex; align-items:center;
        padding:3px 9px; border-radius:var(--r-xs);
        font-size:11px; font-weight:700;
        letter-spacing:.06em; text-transform:uppercase;
        font-family:var(--font-mono) !important;
        border:1px solid transparent;
    }
    .tag-HIGH   { background:var(--red-d);   color:#F87171; border-color:rgba(239,68,68,.25); }
    .tag-MEDIUM { background:var(--amber-d); color:#FBB24F; border-color:rgba(245,158,11,.25); }
    .tag-LOW    { background:var(--green-d); color:#4ADE80; border-color:rgba(34,197,94,.25); }

    /* ── OFFICER PANEL ── */
    .officer-panel { background:var(--bg-surface); border:1px solid var(--border); border-radius:var(--r-lg); overflow:hidden; box-shadow:var(--sh-sm); }
    .officer-header { display:flex; align-items:center; gap:14px; padding:18px 20px; border-bottom:1px solid var(--border); background:var(--bg-raised); }
    .officer-avatar {
        width:42px; height:42px; border-radius:50%;
        background:linear-gradient(135deg,var(--blue),#6366F1);
        color:#fff; display:flex; align-items:center; justify-content:center;
        font-size:16px; font-weight:700; font-family:var(--font-mono) !important;
        flex-shrink:0; border:2px solid var(--border-mid);
    }
    .officer-info { flex:1; min-width:0; }
    .officer-name { font-size:14px; font-weight:600; color:var(--txt-1); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .officer-dept { font-size:12px; color:var(--blue); margin-top:2px; font-weight:500; }
    .avail-badge  { font-size:11px; font-weight:600; padding:3px 10px; border-radius:var(--r-xs); font-family:var(--font-mono) !important; flex-shrink:0; }
    .avail-yes { background:var(--green-d); color:var(--green); border:1px solid rgba(34,197,94,.22); }
    .avail-no  { background:var(--red-d);   color:var(--red);   border:1px solid rgba(239,68,68,.22); }
    .officer-body { padding:16px 20px; }
    .officer-stats { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:14px; }
    .ostat { background:var(--bg-raised); border:1px solid var(--border); border-radius:var(--r-sm); padding:10px 12px; }
    .ostat-label { font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:var(--txt-3); margin-bottom:4px; }
    .ostat-val   { font-size:15px; font-weight:600; color:var(--txt-1); font-family:var(--font-mono) !important; }
    .skill-chip  { display:inline-block; padding:3px 9px; background:var(--bg-raised); border:1px solid var(--border); border-radius:var(--r-xs); font-size:11px; color:var(--txt-2); margin:0 5px 5px 0; font-family:var(--font-mono) !important; }

    /* ── SIMILAR ── */
    .similar-panel { background:var(--bg-surface); border:1px solid var(--border); border-radius:var(--r-lg); overflow:hidden; box-shadow:var(--sh-sm); }
    .sim-row { display:flex; align-items:flex-start; gap:12px; padding:13px 18px; border-bottom:1px solid var(--border); transition:background .12s; }
    .sim-row:last-child { border-bottom:none; }
    .sim-row:hover { background:var(--bg-raised); }
    .sim-num  { font-size:10px; color:var(--txt-4); font-family:var(--font-mono) !important; min-width:18px; padding-top:3px; flex-shrink:0; }
    .sim-body { flex:1; min-width:0; }
    .sim-text { font-size:13px; color:var(--txt-1); line-height:1.5; margin-bottom:6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .sim-meta { display:flex; align-items:center; gap:8px; font-size:11px; font-family:var(--font-mono) !important; color:var(--txt-2); flex-wrap:wrap; }
    .sim-pct  { background:var(--blue-d); color:var(--blue); border:1px solid var(--blue-m); padding:2px 7px; border-radius:var(--r-xs); font-weight:600; }

    /* ── SEC HEADING ── */
    .sec-head { font-size:11px; font-weight:700; letter-spacing:.10em; text-transform:uppercase; color:var(--txt-3); margin-bottom:10px; display:flex; align-items:center; gap:8px; }
    .sec-head::before { content:''; width:2px; height:12px; background:var(--blue); border-radius:2px; flex-shrink:0; }

    hr { border:none !important; height:1px !important; background:var(--border) !important; margin:22px 0 !important; }

    /* ── SIDEBAR ── */
    section[data-testid="stSidebar"] { background:var(--bg-surface) !important; border-right:1px solid var(--border) !important; }
    section[data-testid="stSidebar"] > div:first-child { padding-top:0 !important; }
    .sb-brand { padding:16px; border-bottom:1px solid var(--border); display:flex; align-items:center; gap:10px; }
    .sb-brand-icon { width:32px; height:32px; background:var(--blue); border-radius:var(--r-sm); display:flex; align-items:center; justify-content:center; font-size:15px; flex-shrink:0; }
    .sb-brand-name { font-size:13px; font-weight:700; color:var(--txt-1); letter-spacing:-.01em; }
    .sb-brand-ver  { font-size:10px; color:var(--txt-3); font-family:var(--font-mono) !important; margin-top:1px; }
    .sb-sec { padding:14px 16px; border-bottom:1px solid var(--border); }
    .sb-sec-title  { font-size:9px; font-weight:700; text-transform:uppercase; letter-spacing:.12em; color:var(--txt-4); margin-bottom:12px; }

    [data-testid="stMetricValue"] { font-size:17px !important; font-weight:600 !important; font-family:var(--font-mono) !important; color:var(--txt-1) !important; }
    [data-testid="stMetricLabel"] p { font-size:11px !important; color:var(--txt-2) !important; }

    .sb-ex .stButton > button {
        background:var(--bg-raised) !important; border:1px solid var(--border) !important;
        color:var(--txt-2) !important; font-size:12px !important; font-weight:500 !important;
        padding:7px 12px !important; border-radius:var(--r-sm) !important;
        box-shadow:none !important; width:100% !important; margin-bottom:4px !important;
    }
    .sb-ex .stButton > button:hover {
        background:var(--bg-hover) !important; border-color:var(--border-foc) !important;
        color:var(--txt-1) !important; transform:none !important; box-shadow:none !important;
    }

    /* ── ALERTS ── */
    [data-testid="stAlert"] { background:var(--bg-raised) !important; border:1px solid var(--border) !important; border-radius:var(--r-md) !important; }

    /* ── FILE UPLOADER ── */
    [data-testid="stFileUploader"] section { background:var(--bg-input) !important; border:1px dashed var(--border-mid) !important; border-radius:var(--r-md) !important; color:var(--txt-2) !important; }
    [data-testid="stFileUploader"] section:hover { border-color:var(--border-foc) !important; background:var(--bg-raised) !important; }

    /* ── EMPTY STATE ── */
    .empty-state { text-align:center; padding:60px 24px; background:var(--bg-surface); border:1px solid var(--border); border-radius:var(--r-lg); }
    .empty-state-icon  { font-size:32px; margin-bottom:14px; }
    .empty-state-title { font-size:16px; font-weight:600; color:var(--txt-1); margin-bottom:6px; }
    .empty-state-sub   { font-size:13px; color:var(--txt-2); margin-bottom:20px; }
    .empty-state-cmd   { display:inline-block; background:var(--bg-raised); border:1px solid var(--border-mid); color:var(--blue); padding:8px 18px; border-radius:var(--r-sm); font-family:var(--font-mono) !important; font-size:13px; }

    code { color:var(--blue) !important; font-family:var(--font-mono) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_pipeline():
    from src.pipeline.inference import ComplaintRoutingPipeline
    pipe = ComplaintRoutingPipeline(config_path="configs/config.yaml", models_dir="data/models")
    pipe.load()
    return pipe


def check_models_exist():
    return os.path.exists("data/models/priority_classifier.pkl")


def render_metrics(result: dict):
    priority  = result.get("priority", "?")
    eta       = result.get("eta_days", 0)
    latency   = result.get("processing_time_ms", 0)
    lang      = result.get("language", "en").upper()
    dept      = result.get("department", "—")
    dept_conf = result.get("department_confidence", 0)
    p_conf    = result.get("priority_confidence", 0)

    accent = {"HIGH": "kpi-red", "MEDIUM": "kpi-amber", "LOW": "kpi-green"}.get(priority, "")
    tag    = f'<span class="tag tag-{priority}">{priority}</span>'

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi kpi-blue">
            <div class="kpi-label">Department</div>
            <div class="kpi-val">{dept}</div>
            <div class="kpi-sub">{dept_conf:.0%} confidence</div>
        </div>
        <div class="kpi {accent}">
            <div class="kpi-label">Priority</div>
            <div class="kpi-val" style="padding-top:3px">{tag}</div>
            <div class="kpi-sub">{p_conf:.0%} confidence</div>
        </div>
        <div class="kpi kpi-green">
            <div class="kpi-label">Est. Resolution</div>
            <div class="kpi-val">{eta:.1f}<span style="font-size:12px;color:var(--txt-3);"> d</span></div>
            <div class="kpi-sub">working days</div>
        </div>
        <div class="kpi">
            <div class="kpi-label">Language</div>
            <div class="kpi-val">{lang}</div>
            <div class="kpi-sub">{latency:.0f} ms latency</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_officer(officer: dict):
    name   = officer.get("name", "Unknown")
    dept   = officer.get("department", "Unknown")
    skills = officer.get("skills", [])[:4]
    wl     = officer.get("active_complaints", 0)
    avg_d  = officer.get("avg_resolution_days", 0)
    avail  = officer.get("availability", "Available")

    avail_cls   = "avail-yes" if avail == "Available" else "avail-no"
    skills_html = "".join(f'<span class="skill-chip">{s}</span>' for s in skills)

    st.markdown(f"""
    <div class="officer-panel">
        <div class="officer-header">
            <div class="officer-avatar">{name[0].upper()}</div>
            <div class="officer-info">
                <div class="officer-name">{name}</div>
                <div class="officer-dept">{dept}</div>
            </div>
            <span class="avail-badge {avail_cls}">{avail}</span>
        </div>
        <div class="officer-body">
            <div class="officer-stats">
                <div class="ostat">
                    <div class="ostat-label">Active Cases</div>
                    <div class="ostat-val">{wl}</div>
                </div>
                <div class="ostat">
                    <div class="ostat-label">Avg Resolution</div>
                    <div class="ostat-val">{avg_d:.1f}d</div>
                </div>
            </div>
            <div>{skills_html}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_similar(similar: list):
    rows = ""
    for i, item in enumerate(similar[:5], 1):
        cid   = item.get("complaint_id", "?")
        text  = item.get("text_snippet", "")[:88] + "…"
        score = item.get("similarity_score", 0)
        pri   = item.get("priority", "?")
        rows += f"""
        <div class="sim-row">
            <div class="sim-num">{i:02d}</div>
            <div class="sim-body">
                <div class="sim-text">{text}</div>
                <div class="sim-meta">
                    <span class="sim-pct">{score*100:.0f}%</span>
                    <span>#{cid}</span>
                    <span class="tag tag-{pri}" style="padding:1px 7px;font-size:10px;">{pri}</span>
                </div>
            </div>
        </div>"""
    st.markdown(f'<div class="similar-panel">{rows}</div>', unsafe_allow_html=True)


def render_sidebar():
    st.markdown("""
    <div class="sb-brand">
        <div class="sb-brand-icon">⚡</div>
        <div>
            <div class="sb-brand-name">ComplaintRoute</div>
            <div class="sb-brand-ver">v2.0 · AI Routing Engine</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    model_ok = check_models_exist()

    st.markdown('<div class="sb-sec">', unsafe_allow_html=True)
    st.markdown('<div class="sb-sec-title">System Status</div>', unsafe_allow_html=True)
    if model_ok:
        st.success("Models loaded · Ready", icon="✅")
    else:
        st.error("Models not found")
        st.code("python scripts/train.py", language="bash")
    st.markdown('</div>', unsafe_allow_html=True)

    if model_ok:
        st.markdown('<div class="sb-sec">', unsafe_allow_html=True)
        st.markdown('<div class="sb-sec-title">Model Performance</div>', unsafe_allow_html=True)
        try:
            with open("data/models/training_metrics.json") as f:
                m = json.load(f)
            pc = m.get("priority_classification", {})
            er = m.get("eta_regression", {})
            c1, c2 = st.columns(2)
            c1.metric("F1 Macro", f"{pc.get('f1_macro', 0):.3f}")
            c2.metric("ETA MAE",  f"{er.get('mae', 0):.1f}d")
            c1.metric("Accuracy", f"{pc.get('accuracy', 0):.1%}")
            c2.metric("R² Score", f"{er.get('r2', 0):.3f}")
        except Exception:
            st.caption("Metrics unavailable")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-sec">', unsafe_allow_html=True)
    st.markdown('<div class="sb-sec-title">Example Complaints</div>', unsafe_allow_html=True)
    examples = [
        ("🚰  Water — 3 days no supply",       "There is no water supply in our area for 3 days."),
        ("⚡  Power Outage — Sector 7, 8 hrs",  "Major power outage in Sector 7 for 8 hours."),
        ("🛣️  Road Hazard — pothole on NH-48",  "Large pothole on NH-48 causing accidents."),
        ("🏥  Health Alert — dengue suspected", "Dengue outbreak suspected in our locality."),
        ("🚨  Emergency — building fire",        "Building on fire - immediate danger!"),
    ]
    for label, text in examples:
        st.markdown('<div class="sb-ex">', unsafe_allow_html=True)
        if st.button(label, key=f"ex_{label}"):
            st.session_state.complaint_text = text
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if "complaint_text" not in st.session_state:
        st.session_state.complaint_text = ""
    if "result" not in st.session_state:
        st.session_state.result = None

    with st.sidebar:
        render_sidebar()

    # Top bar
    st.markdown("""
    <div class="topbar">
        <div class="topbar-mark">CR</div>
        <span class="topbar-name">ComplaintRoute</span>
        <div class="topbar-div"></div>
        <span class="topbar-crumb">routing-dashboard</span>
        <div class="topbar-space"></div>
        <div class="topbar-pill"><div class="topbar-pulse"></div>operational</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="page-body">', unsafe_allow_html=True)

    st.markdown("""
    <div class="page-title">
        <h1>Complaint Intake &amp; Routing</h1>
        <p>Submit a complaint to receive priority classification, ETA estimation, and officer assignment.</p>
    </div>
    """, unsafe_allow_html=True)

    if not check_models_exist():
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">⚠️</div>
            <div class="empty-state-title">Models Not Trained</div>
            <div class="empty-state-sub">Train the models before using the routing system.</div>
            <span class="empty-state-cmd">python scripts/train.py</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        return

    pipe = load_pipeline()

    # Input card
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-label">Complaint Input</div>', unsafe_allow_html=True)

    input_type = st.radio(
        label="Input type",
        options=["Text", "Audio", "Video"],
        horizontal=True,
        label_visibility="collapsed",
    )

    text = ""
    audio_file = None
    video_file = None

    if input_type == "Text":
        text = st.text_area(
            label="Complaint description",
            value=st.session_state.complaint_text,
            height=120,
            placeholder="Describe the complaint in any language — English, Hindi, Odia, Urdu…",
            key="text_input",
        )
    elif input_type == "Audio":
        audio_file = st.file_uploader("Audio recording (mp3 / wav / m4a)", type=["wav", "mp3", "m4a"], key="audio_upload")
    else:
        video_file = st.file_uploader("Video clip (mp4 / mov / avi)", type=["mp4", "mov", "avi"], key="video_upload")

    st.markdown('</div>', unsafe_allow_html=True)

    # Actions
    col_btn, col_clr, _ = st.columns([1.3, 0.9, 5])
    with col_btn:
        analyze = st.button("Analyze & Route →", use_container_width=True)
    with col_clr:
        st.markdown('<div class="btn-ghost">', unsafe_allow_html=True)
        clear = st.button("Clear", use_container_width=True) if st.session_state.result else False
        st.markdown('</div>', unsafe_allow_html=True)

    if clear:
        st.session_state.result = None
        st.session_state.complaint_text = ""
        st.rerun()

    if analyze:
        if text.strip():
            with st.spinner("Routing complaint…"):
                result = pipe.process(text=text.strip())
            st.session_state.result = result
            st.session_state.complaint_text = text
        elif audio_file is not None:
            with st.spinner("Transcribing audio…"):
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=audio_file.name) as tmp:
                    tmp.write(audio_file.read())
                    tmp_path = tmp.name
            try:
                st.session_state.result = pipe.process(audio_path=tmp_path)
            except Exception as e:
                st.error(f"Audio processing failed: {e}")
        elif video_file is not None:
            with st.spinner("Extracting audio from video…"):
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=video_file.name) as tmp:
                    tmp.write(video_file.read())
                    tmp_path = tmp.name
            try:
                st.session_state.result = pipe.process(video_path=tmp_path)
            except Exception as e:
                st.error(f"Video processing failed: {e}")
        else:
            st.warning("Please provide a complaint before analyzing.")

    # Results
    if st.session_state.result:
        result = st.session_state.result
        if "error" in result:
            st.error(f"Processing error: {result['error']}")
            st.markdown('</div>', unsafe_allow_html=True)
            return

        st.markdown("---")
        st.markdown('<div class="sec-head">Routing Decision</div>', unsafe_allow_html=True)
        render_metrics(result)

        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            st.markdown('<div class="sec-head">Assigned Officer</div>', unsafe_allow_html=True)
            if result.get("assigned_officer"):
                render_officer(result["assigned_officer"])
            else:
                st.info("No officer assigned.")
        with c2:
            st.markdown('<div class="sec-head">Similar Past Complaints</div>', unsafe_allow_html=True)
            similar = result.get("similar_complaints", [])
            if similar:
                render_similar(similar)
            else:
                st.info("No similar complaints found.")

    st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()