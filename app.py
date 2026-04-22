"""
app.py - Streamlit web interface for the Complaint Auto-Routing System.

Run with: streamlit run app.py
"""

import sys
import os
import json
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Complaint Routing System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS Styling
# ─────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Sora', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f4c75 100%);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(99,179,237,0.2);
    }

    .main-header h1 { font-weight: 800; font-size: 2.2rem; margin: 0; letter-spacing: -0.5px; }
    .main-header p  { font-weight: 300; font-size: 1rem; margin: 0.3rem 0 0; opacity: 0.8; }

    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        text-align: center;
    }

    .metric-card .label { font-size: 0.75rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }
    .metric-card .value { font-size: 1.8rem; font-weight: 800; color: #0f172a; margin-top: 4px; }

    .priority-HIGH   { color: #dc2626; background: #fef2f2; border: 1px solid #fecaca; border-radius: 6px; padding: 2px 10px; font-weight: 700; }
    .priority-MEDIUM { color: #d97706; background: #fffbeb; border: 1px solid #fde68a; border-radius: 6px; padding: 2px 10px; font-weight: 700; }
    .priority-LOW    { color: #059669; background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 6px; padding: 2px 10px; font-weight: 700; }

    .officer-card {
        background: linear-gradient(135deg, #f0f9ff, #e0f2fe);
        border: 1px solid #bae6fd;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
    }

    .officer-card .officer-name { font-size: 1.05rem; font-weight: 700; color: #0c4a6e; }
    .officer-card .officer-dept { font-size: 0.85rem; color: #0369a1; font-weight: 600; }

    .similar-card {
        background: #fafafa;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.6rem;
    }

    .explanation-box {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        border-radius: 0 8px 8px 0;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: #166534;
        margin-top: 0.5rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #1e40af, #3b82f6);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        font-family: 'Sora', sans-serif;
    }

    .stTextArea textarea { font-family: 'Sora', sans-serif; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State / Pipeline Loading
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading AI models...")
def load_pipeline():
    from src.pipeline.inference import ComplaintRoutingPipeline
    pipe = ComplaintRoutingPipeline(
        config_path="configs/config.yaml",
        models_dir="data/models",
    )
    pipe.load()
    return pipe


def check_models_exist() -> bool:
    return os.path.exists("data/models/priority_classifier.pkl")


# ─────────────────────────────────────────────
# Helper renderers
# ─────────────────────────────────────────────

def render_priority_badge(priority: str) -> str:
    cls = f"priority-{priority.upper()}"
    icons = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
    icon = icons.get(priority.upper(), "⚪")
    return f'<span class="{cls}">{icon} {priority}</span>'


def render_result(result: dict):
    if "error" in result:
        st.error(f"❌ Error: {result['error']}")
        return

    # ── Top metrics row ───────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Priority</div>
            <div class="value">{render_priority_badge(result['priority'])}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Estimated ETA</div>
            <div class="value">{result['eta_days']:.1f} days</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        conf_pct = int(result.get("priority_confidence", 0) * 100)
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Confidence</div>
            <div class="value">{conf_pct}%</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Latency</div>
            <div class="value">{result['processing_time_ms']:.0f} ms</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── Two-column layout ─────────────────────────────────────────────
    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        # Assigned officer
        st.markdown("### 👤 Assigned Officer")
        if result.get("assigned_officer"):
            o = result["assigned_officer"]
            avail_color = "🟢" if o["availability"] == "Available" else "🔴"
            st.markdown(f"""
            <div class="officer-card">
                <div class="officer-name">#{o['rank']} {o['name']}</div>
                <div class="officer-dept">{o['department']}</div>
                <div style="margin-top:8px; font-size:0.82rem; color:#374151;">
                    {avail_color} {o['availability']} &nbsp;|&nbsp;
                    📋 {o['active_complaints']} active cases &nbsp;|&nbsp;
                    ⏱️ {o['avg_resolution_days']:.1f} avg days
                </div>
                <div style="margin-top:6px; font-size:0.8rem; color:#6b7280;">
                    Skills: {', '.join(o['skills'][:3])}
                </div>
                <div class="explanation-box">💡 {o['explanation']}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("No available officers found.")

        # Alternative officers
        if result.get("alternative_officers"):
            with st.expander(f"🔄 {len(result['alternative_officers'])} Alternative Officers"):
                for o in result["alternative_officers"]:
                    avail_color = "🟢" if o["availability"] == "Available" else "🔴"
                    st.markdown(f"""
                    <div class="officer-card" style="background: #f8fafc;">
                        <div class="officer-name">#{o['rank']} {o['name']}</div>
                        <div class="officer-dept">{o['department']}</div>
                        <div style="margin-top:6px; font-size:0.8rem; color:#6b7280;">
                            {avail_color} {o['availability']} | Score: {o['workload_adjusted_score']:.3f}
                        </div>
                    </div>""", unsafe_allow_html=True)

    with right_col:
        # Similar complaints
        st.markdown("### 🔍 Similar Past Complaints")
        similar = result.get("similar_complaints", [])
        if similar:
            for sc in similar[:4]:
                p_badge = render_priority_badge(sc['priority']) if sc.get('priority') else ""
                st.markdown(f"""
                <div class="similar-card">
                    <div style="font-size:0.85rem; color:#374151; margin-bottom:4px;">
                        {sc['text_snippet']}
                    </div>
                    <div style="font-size:0.75rem; color:#6b7280; display:flex; gap:12px; flex-wrap:wrap;">
                        <span>📎 {sc['complaint_id']}</span>
                        <span>Sim: {sc['similarity_score']:.2%}</span>
                        <span>{p_badge}</span>
                        <span>⏱ {sc.get('eta_days', '?')} days</span>
                    </div>
                    <div style="font-size:0.75rem; color:#9ca3af; margin-top:3px;">{sc.get('resolution_notes','')}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No similar complaints found in the database.")

    # Raw JSON toggle
    with st.expander("🗂 Raw JSON Response"):
        st.json(result)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ System Status")

        if check_models_exist():
            st.success("✅ Models loaded")
            # Try to show training metrics
            metrics_path = "data/models/training_metrics.json"
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    m = json.load(f)
                st.markdown("**Training Metrics**")
                pc = m.get("priority_classification", {})
                er = m.get("eta_regression", {})
                st.metric("Priority F1", f"{pc.get('f1_macro', 0):.3f}")
                st.metric("ETA MAE",     f"{er.get('mae', 0):.1f} days")
                st.metric("ETA R²",      f"{er.get('r2', 0):.3f}")
        else:
            st.error("❌ Models not found")
            st.info("Run: `python scripts/train.py`")

        st.markdown("---")
        st.markdown("## 📝 Example Complaints")
        examples = {
            "Water":      "There is no water supply in our area for 3 days. Residents are severely affected and need immediate help.",
            "Power":     "Major power outage in Sector 7 for 8 hours. Transformer may be damaged.",
            "Road":       "Large pothole on NH-48 causing accidents daily. Two vehicles damaged yesterday.",
            "Health":     "Dengue outbreak suspected in our locality. Community needs urgent fumigation.",
            "Environ":   "Factory dumping chemical waste in river. Strong smell and dead fish visible.",
            "Odia":      "ଆମାରେ ପାନୀ ନାଇ, ଦୟା 3 ଦିନ ରୁ ପାନୀ ଆସୁ ନାହି।",
            "Hindi":     "हमारे इलाके में पिछले 3 दिनों से पानी नहीं आ रहा है। तुरंत मदद चाहिए।",
        }
        for label, text in examples.items():
            if st.button(label, key=f"ex_{label}"):
                st.session_state["example_text"] = text

        st.markdown("---")
        st.markdown("**About**")
        st.markdown("""
        - 🤖 Multilingual NLP (MiniLM)
        - 🎯 Priority Classification (RF)
        - ⏱️ ETA Regression (XGBoost)
        - 🔍 FAISS Similarity Search
        - 🎙️ Whisper ASR (offline)
        """)


# ─────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────

def main():
    render_sidebar()

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Complaint Auto-Routing System</h1>
        <p>AI-powered · Multilingual · Fully Offline · Real-time Routing</p>
    </div>
    """, unsafe_allow_html=True)

    if not check_models_exist():
        st.error("⚠️ **Models not trained yet.**")
        st.code("python scripts/train.py", language="bash")
        st.stop()

    pipe = load_pipeline()

    # Input tabs
    tab_text, tab_audio, tab_video, tab_eval = st.tabs([
        "📝 Text Input", "🎙️ Audio Upload", "🎬 Video Upload", "📊 Evaluation"
    ])

    # ── Text Input Tab ────────────────────────────────────────────────
    with tab_text:
        default_text = st.session_state.get("example_text", "")
        text_input = st.text_area(
            "Enter complaint text (any language supported):",
            value=default_text,
            height=150,
            placeholder="Describe the complaint here... (English, Hindi, Odia, Urdu, etc.)",
        )
        if st.button("🚀 Analyze & Route Complaint", key="btn_text"):
            if text_input.strip():
                with st.spinner("Analyzing complaint..."):
                    result = pipe.process(text=text_input.strip())
                render_result(result)
            else:
                st.warning("Please enter a complaint.")

    # ── Audio Tab ─────────────────────────────────────────────────────
    with tab_audio:
        st.info("🎙️ Upload an audio file. The system will transcribe it using Whisper (offline) and then route it.")
        audio_file = st.file_uploader(
            "Upload audio complaint (WAV, MP3, M4A, OGG)",
            type=["wav", "mp3", "m4a", "ogg"]
        )
        if audio_file and st.button("🚀 Process Audio Complaint", key="btn_audio"):
            with tempfile.NamedTemporaryFile(suffix=Path(audio_file.name).suffix, delete=False) as tmp:
                tmp.write(audio_file.read())
                tmp_path = tmp.name
            with st.spinner("Transcribing audio..."):
                result = pipe.process(audio_path=tmp_path)
            if "transcript" in result and result["transcript"]:
                st.markdown(f"**Transcript:** _{result['transcript']}_")
            render_result(result)
            os.unlink(tmp_path)

    # ── Video Tab ─────────────────────────────────────────────────────
    with tab_video:
        st.info("🎬 Upload a video file. Audio will be extracted, transcribed, and routed.")
        video_file = st.file_uploader(
            "Upload video complaint (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"]
        )
        if video_file and st.button("🚀 Process Video Complaint", key="btn_video"):
            with tempfile.NamedTemporaryFile(suffix=Path(video_file.name).suffix, delete=False) as tmp:
                tmp.write(video_file.read())
                tmp_path = tmp.name
            with st.spinner("Extracting and transcribing video audio..."):
                result = pipe.process(video_path=tmp_path)
            if "transcript" in result and result["transcript"]:
                st.markdown(f"**Transcript:** _{result['transcript']}_")
            render_result(result)
            os.unlink(tmp_path)

    # ── Evaluation Tab ────────────────────────────────────────────────
    with tab_eval:
        st.markdown("### 📊 System Evaluation")

        metrics_path = "data/models/training_metrics.json"
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                m = json.load(f)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Priority Classification")
                pc = m.get("priority_classification", {})
                for k, v in pc.items():
                    if isinstance(v, (int, float)):
                        st.metric(k.replace("_", " ").title(), f"{v:.4f}")

            with col2:
                st.markdown("#### ETA Regression")
                er = m.get("eta_regression", {})
                for k, v in er.items():
                    if isinstance(v, (int, float)):
                        unit = " days" if "mae" in k or "rmse" in k else ""
                        st.metric(k.upper(), f"{v:.4f}{unit}")

            st.markdown(f"*Trained at: {m.get('trained_at', 'N/A')} on {m.get('num_training_samples', '?')} samples.*")

        if st.button("🔬 Run Live Robustness Tests"):
            from src.evaluation.evaluator import SystemEvaluator
            evaluator = SystemEvaluator(pipe)
            with st.spinner("Running robustness tests..."):
                robustness = evaluator.evaluate_robustness()

            st.markdown("#### Robustness Test Results")
            rows = []
            for case_id, res in robustness.items():
                rows.append({
                    "Test": case_id,
                    "Description": res.get("description", ""),
                    "Success": "✓" if res.get("success") else "✗",
                    "Priority": res.get("priority", "-"),
                    "Language": res.get("language", "-"),
                    "Latency (ms)": res.get("latency_ms", "-"),
                })
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()