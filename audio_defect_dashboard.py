import json
import os
from datetime import datetime
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import soundfile as sf

st.set_page_config(
    page_title="Audio Quality Inspection Dashboard",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Premium UI styling
# -----------------------------
st.markdown(
    """
<style>
:root {
    --primary: #1f4e79;
    --primary-dark: #173b5c;
    --bg-soft: #f6f8fb;
    --card: #ffffff;
    --muted: #6b7280;
    --danger: #e5484d;
    --warning: #f59e0b;
    --success: #16a34a;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #172033;
    letter-spacing: -0.02em;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fafc 0%, #edf2f7 100%);
    border-right: 1px solid #e5e7eb;
}

.hero-card {
    background: linear-gradient(135deg, #ffffff 0%, #eef6ff 100%);
    border: 1px solid #dbeafe;
    border-radius: 24px;
    padding: 28px 32px;
    margin-bottom: 22px;
    box-shadow: 0 12px 35px rgba(31, 78, 121, 0.10);
}
.hero-title {
    font-size: 44px;
    line-height: 1.1;
    font-weight: 800;
    margin: 0;
    color: #111827;
}
.hero-subtitle {
    font-size: 16px;
    color: #6b7280;
    margin-top: 8px;
}
.status-chip {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    background: #eff6ff;
    color: #1d4ed8;
    margin-top: 14px;
    border: 1px solid #bfdbfe;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    padding: 18px 18px;
    border-radius: 18px;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
}
[data-testid="stMetricLabel"] {
    color: #64748b;
    font-weight: 650;
}
[data-testid="stMetricValue"] {
    color: #111827;
    font-weight: 800;
}

div[data-testid="stExpander"] {
    border-radius: 18px !important;
    border: 1px solid #e5e7eb !important;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
    background: #ffffff;
}

.result-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.045);
}
.result-title {
    font-weight: 750;
    color: #111827;
    margin-bottom: 6px;
}
.badge-danger, .badge-success, .badge-neutral {
    display: inline-block;
    padding: 4px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    margin-right: 6px;
}
.badge-danger { background: #fee2e2; color: #b91c1c; }
.badge-success { background: #dcfce7; color: #166534; }
.badge-neutral { background: #f1f5f9; color: #334155; }

.small-muted {
    color: #6b7280;
    font-size: 13px;
}

hr {
    margin-top: 1.3rem;
    margin-bottom: 1.3rem;
}
</style>
""",
    unsafe_allow_html=True,
)

RESULTS_FILE = "dataset_results.json"


@st.cache_data
def load_results(results_file: str):
    if not os.path.exists(results_file):
        return []
    with open(results_file, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_audio(file_path: str):
    audio, sr = librosa.load(file_path, sr=None, mono=True)
    return audio, sr


def safe_int(value, default=0):
    try:
        return int(value)
    except Exception:
        return default


def build_rows(results):
    rows = []
    for item in results:
        rows.append(
            {
                "file": item.get("file", ""),
                "path": item.get("path", ""),
                "length": round(float(item.get("length", 0)), 2),
                "prediction": item.get("prediction", "unknown"),
                "label": item.get("label", "unknown"),
                "pop_count": safe_int(item.get("pop_count", 0)),
                "click_count": safe_int(item.get("click_count", 0)),
                "crackle_count": safe_int(item.get("crackle_count", 0)),
                "pop_count_extra": safe_int(item.get("pop_count_extra", 0)),
                "click_count_extra": safe_int(item.get("click_count_extra", 0)),
                "crackle_count_extra": safe_int(item.get("crackle_count_extra", 0)),
                "frequency_exit_count_1": safe_int(item.get("frequency_exit_count_1", 0)),
                "frequency_exit_count_2": safe_int(item.get("frequency_exit_count_2", 0)),
                "total_audio_check": item.get("total_audio_check", False),
            }
        )
    return rows


def extract_events(item):
    events = []
    for t in item.get("pop_times", []):
        events.append({"time": float(t), "type": "pop"})
    for t in item.get("click_times", []):
        events.append({"time": float(t), "type": "click"})
    for t in item.get("crackle_times", []):
        events.append({"time": float(t), "type": "crackle"})
    return sorted(events, key=lambda x: x["time"])


def plot_waveform(audio, sr, item):
    times = np.arange(len(audio)) / sr
    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fbfdff")

    ax.plot(times, audio, linewidth=0.65, label="waveform", color="#2563eb")
    ax.set_title(f"Waveform - {item.get('file', 'audio')}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)

    color_map = {"pop": "#dc2626", "click": "#f97316", "crackle": "#9333ea"}
    added_labels = set()
    for event_type, key in [("pop", "pop_times"), ("click", "click_times"), ("crackle", "crackle_times")]:
        for t in item.get(key, []):
            label = event_type if event_type not in added_labels else None
            ax.axvline(x=t, color=color_map[event_type], linestyle="--", alpha=0.68, label=label)
            added_labels.add(event_type)

    ax.legend(loc="upper right", frameon=True)
    return fig


def plot_event_zoom(audio, sr, event_time, event_type, window_sec=0.08):
    center = int(event_time * sr)
    half_window = int(window_sec * sr)
    start = max(0, center - half_window)
    end = min(len(audio), center + half_window)
    segment = audio[start:end]
    seg_times = np.arange(start, end) / sr

    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fbfdff")
    ax.plot(seg_times, segment, linewidth=1.1, color="#2563eb")
    ax.axvline(event_time, color="#ef4444", linestyle="--", alpha=0.9)
    ax.set_title(f"Zoomed Event View - {event_type} @ {event_time:.3f}s", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    return fig


def render_hero():
    st.markdown(
        """
<div class="hero-card">
    <div class="hero-title">🎧 Audio Quality Inspection Dashboard</div>
    <div class="hero-subtitle">Visual inspection for pops, clicks, crackles, waveform markers, event playback and email reporting.</div>
    <span class="status-chip">Rule-based audio defect detection</span>
</div>
""",
        unsafe_allow_html=True,
    )


def render_summary_cards(rows):
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    total_files = len(rows)
    predicted_clean = sum(1 for r in rows if r["prediction"] == "clean")
    predicted_scratched = sum(1 for r in rows if r["prediction"] == "scratched")
    total_pops = sum(r["pop_count"] for r in rows)
    total_clicks = sum(r["click_count"] for r in rows)
    total_crackles = sum(r["crackle_count"] for r in rows)
    c1.metric("Total files", total_files)
    c2.metric("Predicted clean", predicted_clean)
    c3.metric("Predicted scratched", predicted_scratched)
    c4.metric("Total pops", total_pops)
    c5.metric("Total clicks", total_clicks)
    c6.metric("Total crackles", total_crackles)


def build_scratched_report_data(results):
    report_data = []
    for item in results:
        if item.get("prediction") == "scratched":
            report_data.append(
                {
                    "file": item.get("file", ""),
                    "path": item.get("path", ""),
                    "length": float(item.get("length", 0)),
                    "pop_count": safe_int(item.get("pop_count", 0)),
                    "click_count": safe_int(item.get("click_count", 0)),
                    "crackle_count": safe_int(item.get("crackle_count", 0)),
                    "pop_count_extra": safe_int(item.get("pop_count_extra", 0)),
                    "click_count_extra": safe_int(item.get("click_count_extra", 0)),
                    "crackle_count_extra": safe_int(item.get("crackle_count_extra", 0)),
                    "frequency_exit_count_1": safe_int(item.get("frequency_exit_count_1", 0)),
                    "frequency_exit_count_2": safe_int(item.get("frequency_exit_count_2", 0)),
                }
            )
    return report_data


# ⚠️ USER CONFIGURATION REQUIRED:
# This dashboard sends emails using the sender credentials defined in main.py.
# To use another email account, open main.py and update send_alert_email():
#   from_email = "your_email@gmail.com"
#   app_password = "your_gmail_app_password"
# For Gmail, use an App Password, not your normal Gmail password.
def send_dashboard_email_report(results, rows, to_email):
    try:
        from main import create_pdf_report, send_alert_email
    except Exception as exc:
        raise RuntimeError(f"Could not import email/PDF functions from main.py: {exc}")

    scratched_data = build_scratched_report_data(results)
    if not scratched_data:
        raise RuntimeError("No scratched files found. Email report was not sent.")

    pdf_path = "audio_defect_report_dashboard.pdf"
    create_pdf_report(pdf_path, scratched_data)

    total_files = len(rows)
    total_scratched = sum(1 for r in rows if r["prediction"] == "scratched")
    total_clean = sum(1 for r in rows if r["prediction"] == "clean")
    total_pops = sum(r["pop_count"] for r in rows)
    total_clicks = sum(r["click_count"] for r in rows)
    total_crackles = sum(r["crackle_count"] for r in rows)
    analysis_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    subject = f"Audio Defect Detection Report - {total_scratched} defective files detected"
    body = f"""Dear Recipient,

This email was sent from the Audio Quality Inspection Dashboard.

The analysis report was generated on {analysis_date}.

Summary of analysis:
- Total processed files: {total_files}
- Predicted clean files: {total_clean}
- Predicted scratched files: {total_scratched}
- Total pops: {total_pops}
- Total clicks: {total_clicks}
- Total crackles: {total_crackles}

A detailed report of the detected defects is provided in the attached PDF document.

Kind regards,
sinem savas
"""
    send_alert_email(subject, body, to_email, pdf_path)
    return pdf_path


# -----------------------------
# App layout
# -----------------------------
render_hero()

results = load_results(RESULTS_FILE)
if not results:
    st.warning("dataset_results.json not found or empty. First run your analysis script to generate results.")
    st.stop()

rows = build_rows(results)
render_summary_cards(rows)

with st.expander("📧 Email Report", expanded=False):
    st.info(
        "Emails are sent manually from this dashboard. To use another sender account, update `from_email` and `app_password` in `main.py`."
    )
    recipient_email = st.text_input("Recipient email", placeholder="example@gmail.com")
    send_disabled = not recipient_email.strip()
    if st.button("📨 Send Email Report", type="primary", disabled=send_disabled):
        try:
            pdf_path = send_dashboard_email_report(results, rows, recipient_email.strip())
            st.success(f"Email sent successfully. PDF report created: {pdf_path}")
        except Exception as exc:
            st.error(f"Email could not be sent: {exc}")

prediction_options = sorted({r["prediction"] for r in rows if r.get("prediction") is not None})
label_options = sorted({r["label"] for r in rows if r.get("label") is not None})
max_pop = max((r["pop_count"] for r in rows), default=0)
max_click = max((r["click_count"] for r in rows), default=0)
max_crackle = max((r["crackle_count"] for r in rows), default=0)

with st.sidebar:
    st.header("🎛️ Filters")
    prediction_filter = st.multiselect("Prediction", options=prediction_options, default=prediction_options)
    label_filter = st.multiselect("Label", options=label_options, default=label_options)
    st.divider()
    min_pop = st.slider("Minimum pop count", 0, max_pop, 0) if max_pop > 0 else 0
    if max_pop == 0:
        st.caption("No pop events detected in this dataset.")
    min_click = st.slider("Minimum click count", 0, max_click, 0) if max_click > 0 else 0
    if max_click == 0:
        st.caption("No click events detected in this dataset.")
    min_crackle = st.slider("Minimum crackle count", 0, max_crackle, 0) if max_crackle > 0 else 0
    if max_crackle == 0:
        st.caption("No crackle events detected in this dataset.")

filtered_rows = [
    r
    for r in rows
    if r["prediction"] in prediction_filter
    and r["label"] in label_filter
    and r["pop_count"] >= min_pop
    and r["click_count"] >= min_click
    and r["crackle_count"] >= min_crackle
]

st.divider()
tab_results, tab_inspection, tab_events, tab_alerts = st.tabs(
    ["📁 Dataset Results", "🔎 File Inspection", "🎯 Event Review", "🚨 Alert Status"]
)

with tab_results:
    st.subheader("Dataset Results")
    if not filtered_rows:
        st.info("No files match the current filters.")
        st.stop()

    table_df = pd.DataFrame(filtered_rows)[
        ["file", "prediction", "label", "length", "pop_count", "click_count", "crackle_count", "frequency_exit_count_1", "frequency_exit_count_2"]
    ]
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.markdown("#### File Summary Cards")
    for r in filtered_rows:
        status_class = "badge-danger" if r["prediction"] == "scratched" else "badge-success"
        status_text = "Scratched" if r["prediction"] == "scratched" else "Clean"
        st.markdown(
            f"""
<div class="result-card">
    <div class="result-title">{'🔴' if r['prediction'] == 'scratched' else '🟢'} {r['file']}</div>
    <span class="{status_class}">{status_text}</span>
    <span class="badge-neutral">Pops: {r['pop_count']}</span>
    <span class="badge-neutral">Clicks: {r['click_count']}</span>
    <span class="badge-neutral">Crackles: {r['crackle_count']}</span>
    <div class="small-muted">{r['path']}</div>
</div>
""",
            unsafe_allow_html=True,
        )

selected_file = st.selectbox("Select audio file", [r["path"] for r in filtered_rows])
selected_item = next((item for item in results if item.get("path") == selected_file), None)
if not selected_item:
    st.error("Selected file could not be found in results.")
    st.stop()

with tab_inspection:
    left, right = st.columns([2, 1], gap="large")
    with left:
        st.subheader("Audio Overview")
        if os.path.exists(selected_file):
            with open(selected_file, "rb") as audio_file:
                st.audio(audio_file.read())
            audio, sr = load_audio(selected_file)
            st.pyplot(plot_waveform(audio, sr, selected_item), use_container_width=True)
        else:
            st.error(f"Audio file not found: {selected_file}")

    with right:
        st.subheader("File Details")
        defect_score = (
            safe_int(selected_item.get("pop_count", 0))
            + safe_int(selected_item.get("click_count", 0))
            + safe_int(selected_item.get("crackle_count", 0))
        ) / max(float(selected_item.get("length", 1)), 1)
        st.metric("Defect density", round(defect_score, 2))
        c1, c2, c3 = st.columns(3)
        c1.metric("Pops", safe_int(selected_item.get("pop_count", 0)))
        c2.metric("Clicks", safe_int(selected_item.get("click_count", 0)))
        c3.metric("Crackles", safe_int(selected_item.get("crackle_count", 0)))
        risk = min(defect_score / 2, 1.0)
        st.progress(risk)
        if risk > 0.6:
            st.error("High defect risk")
        elif risk > 0.3:
            st.warning("Moderate defect risk")
        else:
            st.success("Low defect risk")
        st.json(
            {
                "file": selected_item.get("file"),
                "prediction": selected_item.get("prediction"),
                "label": selected_item.get("label"),
                "length": selected_item.get("length"),
                "pop_count": selected_item.get("pop_count"),
                "click_count": selected_item.get("click_count"),
                "crackle_count": selected_item.get("crackle_count"),
                "frequency_exit_count_1": selected_item.get("frequency_exit_count_1"),
                "frequency_exit_count_2": selected_item.get("frequency_exit_count_2"),
                "artefact_valide_check": selected_item.get("artefact_valide_check"),
                "frequency_exit_check": selected_item.get("frequency_exit_check"),
                "total_audio_check": selected_item.get("total_audio_check"),
            }
        )

with tab_events:
    st.subheader("Detected Events")
    events = extract_events(selected_item)
    if not events:
        st.success("No pop/click/crackle events detected for this file.")
    else:
        event_left, event_right = st.columns([1, 2], gap="large")
        with event_left:
            selected_event_index = st.selectbox(
                "Select event",
                options=list(range(len(events))),
                format_func=lambda i: f"{events[i]['type']} @ {events[i]['time']:.3f}s",
            )
            st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
        with event_right:
            if os.path.exists(selected_file):
                audio, sr = load_audio(selected_file)
                event_time = float(events[selected_event_index]["time"])
                event_type = str(events[selected_event_index]["type"])
                st.pyplot(plot_event_zoom(audio, sr, event_time, event_type), use_container_width=True)
                start = max(0, int((event_time - 0.3) * sr))
                end = min(len(audio), int((event_time + 0.3) * sr))
                segment = audio[start:end]
                temp_path = Path("temp_event_preview.wav")
                sf.write(temp_path, segment, sr)
                st.markdown("### 🔊 Event Audio Preview")
                with open(temp_path, "rb") as f:
                    st.audio(f.read())

with tab_alerts:
    st.subheader("Alert Status")
    if selected_item.get("prediction") == "scratched":
        st.error("🚨 ALERT: Audio contains significant defects")
        st.markdown("**Recommended next step:** Inspect detected events and review the PDF report before accepting the audio file.")
    else:
        st.success("✅ No alert needed")
        st.markdown("**Recommended next step:** Audio quality is acceptable according to the current thresholds.")

st.caption("Run with: python -m streamlit run audio_defect_dashboard_premium.py")
