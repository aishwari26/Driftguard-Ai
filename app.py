import io
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from river.drift import ADWIN
from sklearn.base import clone
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

st.set_page_config(
    page_title="DriftGuard AI — Autonomous Model Watchdog",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MAX_CLOUD_ROWS = int(os.getenv("MAX_DEMO_ROWS", "40000"))

# ==============================================================================
# CUSTOM SAAS / MLOPS COMMAND CENTER STYLING
# ==============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main page background */
.stApp {
    background: radial-gradient(circle at 15% 10%, #132238 0%, #0B1120 45%, #070B14 100%);
    color: #F8FAFC;
}

/* Hide default Streamlit top header bar & footer */
header[data-testid="stHeader"] {background: transparent;}
footer {visibility: hidden;}

/* Hero Banner */
.hero-box {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(56, 189, 248, 0.10) 50%, rgba(15, 23, 42, 0.85) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 20px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}
.hero-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
}
.status-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.4);
}
.tech-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    color: #7DD3FC;
    border: 1px solid rgba(56, 189, 248, 0.3);
}
.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #FFFFFF 0%, #A7F3D0 55%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 8px 0;
}
.hero-sub {
    color: #CBD5E1;
    font-size: 1.02rem;
    line-height: 1.55;
    margin: 0;
    max-width: 860px;
}

/* 3-Step Pipeline Strip */
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 14px 0 22px 0;
}
.pipe-card {
    background: rgba(17, 24, 39, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 14px 18px;
}
.pipe-step {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #38BDF8;
    font-weight: 600;
    text-transform: uppercase;
}
.pipe-heading {
    font-size: 0.98rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 3px 0;
}
.pipe-desc {
    font-size: 0.83rem;
    color: #94A3B8;
    margin: 0;
}

/* Styled Navigation Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: rgba(15, 23, 42, 0.85);
    padding: 8px;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.18);
}
.stTabs [data-baseweb="tab"] {
    height: 44px;
    border-radius: 10px;
    padding: 0 20px;
    font-weight: 600;
    color: #94A3B8;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(56, 189, 248, 0.22)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(52, 211, 153, 0.45) !important;
}

/* Glass Metric Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.88) 100%);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
}
div[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* File Uploader Dropzones */
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(15, 23, 42, 0.75);
    border: 1.5px dashed rgba(56, 189, 248, 0.45);
    border-radius: 14px;
    transition: all 0.2s ease;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #10B981;
    background: rgba(16, 185, 129, 0.08);
}

/* Primary Action Button */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #10B981 0%, #059669 50%, #0284C7 100%);
    color: #FFFFFF;
    font-weight: 700;
    font-size: 1.02rem;
    border: none;
    border-radius: 12px;
    padding: 0.72rem 1.4rem;
    box-shadow: 0 8px 24px rgba(16, 185, 129, 0.32);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(16, 185, 129, 0.48);
}

/* Endpoint & Info Cards */
.api-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-left: 4px solid #10B981;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
.method-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    background: rgba(16, 185, 129, 0.2);
    color: #34D399;
    padding: 3px 9px;
    border-radius: 6px;
    margin-right: 8px;
}
.endpoint-path {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    font-weight: 600;
    color: #F8FAFC;
}
</style>
""",
    unsafe_allow_html=True,
)


def record_private_server_log(
    project_label: str,
    model_class: str,
    task_type: str,
    rows_monitored: int,
    drift_triggered: bool,
    drift_row: int | None,
    v1_metric: str,
    v2_renewed_metric: str,
) -> None:
    """Prints a single audit line to Render's private server logs (invisible on the public website)."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    status = f"DRIFT_ROW_{drift_row}" if drift_triggered else "HEALTHY"
    print(
        f"[DRIFTGUARD_AUDIT] {ts} | project={project_label} | model={model_class} "
        f"| task={task_type} | rows={rows_monitored} | status={status} "
        f"| v1={v1_metric} | v2={v2_renewed_metric}",
        flush=True,
    )


@st.cache_data(max_entries=2)
def build_sample_assets() -> tuple[bytes, bytes]:
    """Builds a real pre-trained v1 model and a drifting CSV dataset for 1-click testing."""
    rng = np.random.default_rng(42)
    n_train = 350
    sqft_tr = rng.uniform(800, 3200, n_train)
    beds_tr = rng.integers(1, 6, n_train)
    age_tr = rng.uniform(0, 35, n_train)
    X_tr = pd.DataFrame({"sqft": sqft_tr, "bedrooms": beds_tr, "age_years": age_tr})
    y_tr = 150 * sqft_tr + 20000 * beds_tr - 600 * age_tr + rng.normal(0, 10000, n_train)

    sample_model = RandomForestRegressor(n_estimators=40, random_state=42)
    sample_model.fit(X_tr, y_tr)

    model_buf = io.BytesIO()
    joblib.dump(sample_model, model_buf)

    n_norm, n_shift = 80, 120
    sqft_1 = rng.uniform(800, 3200, n_norm)
    beds_1 = rng.integers(1, 6, n_norm)
    age_1 = rng.uniform(0, 35, n_norm)
    y_1 = 150 * sqft_1 + 20000 * beds_1 - 600 * age_1 + rng.normal(0, 10000, n_norm)

    sqft_2 = rng.uniform(800, 3200, n_shift)
    beds_2 = rng.integers(1, 6, n_shift)
    age_2 = rng.uniform(0, 35, n_shift)
    y_2 = 270 * sqft_2 + 48000 * beds_2 - 200 * age_2 + rng.normal(0, 12000, n_shift)

    df_stream = pd.DataFrame(
        {
            "sqft": np.concatenate([sqft_1, sqft_2]).round(1),
            "bedrooms": np.concatenate([beds_1, beds_2]),
            "age_years": np.concatenate([age_1, age_2]).round(1),
            "price": np.concatenate([y_1, y_2]).round(2),
        }
    )
    return model_buf.getvalue(), df_stream.to_csv(index=False).encode("utf-8")


def load_uploaded_model(raw_bytes: bytes):
    buf = io.BytesIO(raw_bytes)
    try:
        return joblib.load(buf)
    except Exception:
        buf.seek(0)
        return pickle.loads(buf.read())


def detect_task_type(model, y: pd.Series) -> str:
    if hasattr(model, "classes_"):
        return "Classification"
    if y.dtype == "object" or y.dtype.name == "category" or y.nunique() <= 12:
        return "Classification"
    return "Regression"


# ==============================================================================
# HERO BANNER & 3-STEP PIPELINE VISUALIZER
# ==============================================================================
st.markdown(
    """
<div class="hero-box">
<div class="hero-badge-row">
<span class="status-pill">● WATCHDOG ONLINE</span>
<span class="tech-pill">ADWIN STATISTICAL DETECTOR</span>
<span class="tech-pill">ZERO-DOWNTIME MODEL CLONING</span>
</div>
<h1 class="hero-title">🛡️ DriftGuard AI</h1>
<p class="hero-sub">
Autonomous ML Model Fall Detection & Self-Healing Platform. Stream live data through any scikit-learn model,
pinpoint the exact row where concept drift breaks accuracy, and automatically retrain a verified replacement model.
</p>
</div>

<div class="pipeline-grid">
<div class="pipe-card">
<div class="pipe-step">Step 01 • Ingest</div>
<div class="pipe-heading">Upload Model & Data Stream</div>
<p class="pipe-desc">Inspects model parameters, feature schema, and task type automatically.</p>
</div>
<div class="pipe-card">
<div class="pipe-step">Step 02 • Detect</div>
<div class="pipe-heading">ADWIN Concept Drift Watchdog</div>
<p class="pipe-desc">Monitors normalized prediction errors row-by-row to catch sudden accuracy drops.</p>
</div>
<div class="pipe-card">
<div class="pipe-step">Step 03 • Self-Heal</div>
<div class="pipe-heading">Clone, Retrain & Export v2</div>
<p class="pipe-desc">Automatically fits a fresh replacement model on shifted data and exports .pkl.</p>
</div>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "🚀 Upload & Auto-Heal Sandbox",
        "🚆 Railway Fleet Case Study",
        "🔌 REST API & Architecture",
    ]
)

# ==============================================================================
# TAB 1: UPLOAD MODEL + DATASET -> DETECT BREAKING POINT -> AUTO-RENEW
# ==============================================================================
with tab1:
    sample_model_bytes, sample_csv_bytes = build_sample_assets()

    with st.expander("💡 Quick-Start Sandbox Assets (1-Click Sample Model & Drifting Dataset)", expanded=True):
        c_dl1, c_dl2, c_dl3 = st.columns([1, 1, 1.35])
        c_dl1.download_button(
            "⬇️ Download sample_model_v1.pkl",
            data=sample_model_bytes,
            file_name="sample_model_v1.pkl",
            mime="application/octet-stream",
            use_container_width=True,
        )
        c_dl2.download_button(
            "⬇️ Download drifting_housing_data.csv",
            data=sample_csv_bytes,
            file_name="drifting_housing_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
        use_builtin = c_dl3.checkbox("⚡ Use built-in sample model & dataset automatically", value=True)

    col_up1, col_up2 = st.columns(2, gap="large")
    with col_up1:
        project_label = st.text_input("🏷️ Project / Model Identifier", value="house-price-predictor")
        uploaded_model_file = st.file_uploader("1️⃣ Upload Trained Model (.pkl or .joblib)", type=["pkl", "joblib"])
    with col_up2:
        adwin_sensitivity = st.slider(
            "🎛️ ADWIN Drift Sensitivity (higher = triggers faster on sudden error spikes)",
            min_value=0.002,
            max_value=0.05,
            value=0.015,
            step=0.002,
            format="%.3f",
        )
        uploaded_csv_file = st.file_uploader("2️⃣ Upload Incoming Dataset Stream (.csv)", type=["csv"])

    active_model = None
    active_df = None

    if uploaded_model_file is not None and uploaded_csv_file is not None:
        try:
            active_model = load_uploaded_model(uploaded_model_file.getvalue())
            active_df = pd.read_csv(uploaded_csv_file)
        except Exception as exc:
            st.error(f"Could not read uploaded files: {exc}")
    elif use_builtin:
        active_model = load_uploaded_model(sample_model_bytes)
        active_df = pd.read_csv(io.BytesIO(sample_csv_bytes))

    if active_model is not None and active_df is not None:
        st.markdown("---")
        st.subheader("🔍 Model & Stream Inspector")

        target_col = st.selectbox(
            "🎯 Select Target (Ground-Truth) Column in Dataset",
            options=list(active_df.columns),
            index=len(active_df.columns) - 1,
        )

        feature_cols = [c for c in active_df.columns if c != target_col]
        if hasattr(active_model, "feature_names_in_"):
            expected = list(active_model.feature_names_in_)
            if all(c in active_df.columns for c in expected):
                feature_cols = expected

        model_class_name = type(active_model).__name__
        task_type = detect_task_type(active_model, active_df[target_col])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🧠 Model Architecture", model_class_name)
        m2.metric("📐 Detected Task", task_type)
        m3.metric("🔢 Input Features", len(feature_cols))
        m4.metric("🌊 Stream Rows", f"{len(active_df):,}")

        with st.expander("🧬 Inspect Model Hyperparameters & Incoming Data Preview"):
            p_col, d_col = st.columns(2)
            p_col.json(active_model.get_params() if hasattr(active_model, "get_params") else {"model": str(active_model)})
            d_col.dataframe(active_df.head(8), use_container_width=True)

        st.write("")
        if st.button("▶️ Run Live Drift Monitor & Auto-Renewal", type="primary", use_container_width=True):
            clean_df = active_df[feature_cols + [target_col]].dropna().reset_index(drop=True)
            if len(clean_df) < 30:
                st.error("Please provide at least 30 clean rows so DriftGuard can calibrate a baseline and monitor drift.")
            else:
                try:
                    with st.status("🛰️ Streaming live predictions through ADWIN Watchdog...", expanded=True) as status_box:
                        X_all = clean_df[feature_cols]
                        y_all = clean_df[target_col]

                        split_idx = max(20, int(len(clean_df) * 0.25))
                        X_base, y_base = X_all.iloc[:split_idx], y_all.iloc[:split_idx]
                        X_stream, y_stream = (
                            X_all.iloc[split_idx:].reset_index(drop=True),
                            y_all.iloc[split_idx:].reset_index(drop=True),
                        )

                        st.write("1. Calibrating healthy error baseline on initial data window...")
                        base_preds = active_model.predict(X_base)
                        stream_preds_v1 = active_model.predict(X_stream)

                        if task_type == "Classification":
                            base_errors = (np.asarray(base_preds) != np.asarray(y_base)).astype(float)
                            stream_errors = (np.asarray(stream_preds_v1) != np.asarray(y_stream)).astype(float)
                        else:
                            y_scale = max(float(np.std(y_base)), 1e-6)
                            base_errors = np.abs(np.asarray(y_base, dtype=float) - np.asarray(base_preds, dtype=float)) / y_scale
                            stream_errors = np.abs(np.asarray(y_stream, dtype=float) - np.asarray(stream_preds_v1, dtype=float)) / y_scale

                        med = float(np.median(base_errors))
                        p95 = float(np.quantile(base_errors, 0.95))
                        scale = max(p95 - med, 1e-3)

                        adwin = ADWIN(delta=adwin_sensitivity, clock=5)
                        for e in base_errors:
                            adwin.update(float((e - med) / scale))

                        st.write("2. Scanning incoming production stream for statistical concept drift...")
                        drift_row = None
                        for idx, e in enumerate(stream_errors):
                            adwin.update(float((e - med) / scale))
                            if adwin.drift_detected and drift_row is None:
                                drift_row = idx

                        if drift_row is not None:
                            st.write(f"3. 🚨 Drift detected at Stream Row #{drift_row + 1}! Cloning & retraining replacement model...")
                            status_box.update(
                                label=f"🚨 Drift Caught at Row #{drift_row + 1} — Auto-Renewal Complete!",
                                state="complete",
                                expanded=False,
                            )
                        else:
                            status_box.update(label="✅ Stream Verified — Model Healthy!", state="complete", expanded=False)

                    if drift_row is not None:
                        st.error(
                            f"🚨 **MODEL FALL TRIGGERED at Stream Row #{drift_row + 1}!** "
                            f"Prediction error diverged beyond baseline bounds. Replacement model (`v2.0-renewed`) has been trained and verified."
                        )

                        post_X = X_stream.iloc[drift_row:]
                        post_y = y_stream.iloc[drift_row:]

                        if len(post_X) >= 20:
                            retrain_cut = max(10, int(len(post_X) * 0.65))
                            X_retrain, y_retrain = post_X.iloc[:retrain_cut], post_y.iloc[:retrain_cut]
                            X_eval, y_eval = post_X.iloc[retrain_cut:], post_y.iloc[retrain_cut:]
                        else:
                            X_retrain, y_retrain = post_X, post_y
                            X_eval, y_eval = post_X, post_y

                        renewed_model = clone(active_model)
                        renewed_model.fit(X_retrain, y_retrain)

                        v1_eval_preds = active_model.predict(X_eval)
                        v2_eval_preds = renewed_model.predict(X_eval)

                        if task_type == "Classification":
                            v1_score = accuracy_score(y_eval, v1_eval_preds) * 100
                            v2_score = accuracy_score(y_eval, v2_eval_preds) * 100
                            v1_label = f"{v1_score:.1f}% Accuracy"
                            v2_label = f"{v2_score:.1f}% Accuracy"
                            delta_text = f"+{v2_score - v1_score:.1f}% Gain"
                        else:
                            v1_mae = mean_absolute_error(y_eval, v1_eval_preds)
                            v2_mae = mean_absolute_error(y_eval, v2_eval_preds)
                            v2_r2 = r2_score(y_eval, v2_eval_preds)
                            err_drop = ((v1_mae - v2_mae) / max(v1_mae, 1e-6)) * 100
                            v1_label = f"MAE: {v1_mae:,.2f}"
                            v2_label = f"MAE: {v2_mae:,.2f} (R²: {v2_r2:.3f})"
                            delta_text = f"-{err_drop:.1f}% Error Drop"

                        r1, r2, r3 = st.columns(3)
                        r1.metric("⚡ Drift Trigger Point", f"Stream Row #{drift_row + 1}", delta="ADWIN Alert")
                        r2.metric("📉 Fallen Model (v1)", v1_label, delta="Degraded", delta_color="inverse")
                        r3.metric("🛡️ Renewed Model (v2)", v2_label, delta=delta_text)

                        v2_full_stream_preds = renewed_model.predict(X_stream)
                        if task_type == "Classification":
                            v2_stream_errors = (np.asarray(v2_full_stream_preds) != np.asarray(y_stream)).astype(float)
                        else:
                            v2_stream_errors = np.abs(np.asarray(y_stream, dtype=float) - np.asarray(v2_full_stream_preds, dtype=float)) / y_scale

                        window = max(3, len(stream_errors) // 25)
                        v1_smooth = pd.Series(stream_errors).rolling(window, min_periods=1).mean()
                        v2_smooth = pd.Series(v2_stream_errors).rolling(window, min_periods=1).mean()

                        fig = go.Figure()
                        fig.add_trace(
                            go.Scatter(
                                y=v1_smooth,
                                mode="lines",
                                name="Original Model (v1) Error",
                                line=dict(color="#F43F5E", width=3),
                                fill="tozeroy",
                                fillcolor="rgba(244, 63, 94, 0.14)",
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=list(range(drift_row, len(v2_smooth))),
                                y=v2_smooth.iloc[drift_row:],
                                mode="lines",
                                name="Renewed Model (v2) Error",
                                line=dict(color="#10B981", width=3.5),
                                fill="tozeroy",
                                fillcolor="rgba(16, 185, 129, 0.18)",
                            )
                        )
                        fig.add_vline(
                            x=drift_row,
                            line_dash="dash",
                            line_color="#FBBF24",
                            line_width=2,
                            annotation_text="🚨 Drift Trigger & Auto-Retrain",
                            annotation_font_color="#FBBF24",
                            annotation_position="top left",
                        )
                        fig.update_layout(
                            template="plotly_dark",
                            paper_bgcolor="rgba(15, 23, 42, 0.78)",
                            plot_bgcolor="rgba(11, 17, 32, 0.85)",
                            title=dict(
                                text="Live Telemetry Stream: Model Fall (v1) vs. Auto-Renewal Recovery (v2)",
                                font=dict(size=16, color="#F8FAFC"),
                            ),
                            xaxis_title="Incoming Stream Row Index",
                            yaxis_title="Normalized Prediction Error (Lower is Better)",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            height=430,
                            margin=dict(l=20, r=20, t=65, b=25),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        renewed_buf = io.BytesIO()
                        joblib.dump(renewed_model, renewed_buf)
                        st.download_button(
                            "⬇️ Download Renewed Replacement Model (renewed_model_v2.pkl)",
                            data=renewed_buf.getvalue(),
                            file_name=f"{project_label}_renewed_v2.pkl",
                            mime="application/octet-stream",
                            type="primary",
                        )

                        record_private_server_log(
                            project_label=project_label,
                            model_class=model_class_name,
                            task_type=task_type,
                            rows_monitored=len(clean_df),
                            drift_triggered=True,
                            drift_row=drift_row + 1,
                            v1_metric=v1_label,
                            v2_renewed_metric=v2_label,
                        )
                    else:
                        st.success("✅ **Model Healthy:** No concept drift detected across the incoming data stream. Renewal was not needed.")
                        if task_type == "Classification":
                            v1_label = f"{accuracy_score(y_stream, stream_preds_v1) * 100:.1f}% Accuracy"
                        else:
                            v1_label = f"MAE: {mean_absolute_error(y_stream, stream_preds_v1):,.2f}"

                        record_private_server_log(
                            project_label=project_label,
                            model_class=model_class_name,
                            task_type=task_type,
                            rows_monitored=len(clean_df),
                            drift_triggered=False,
                            drift_row=None,
                            v1_metric=v1_label,
                            v2_renewed_metric="N/A (Healthy)",
                        )
                except Exception as exc:
                    st.error(f"Error running model inference/retraining: {exc}")

# ==============================================================================
# TAB 2: INDUSTRIAL RAILWAY FLEET CASE STUDY
# ==============================================================================
with tab2:
    st.subheader("🚆 Industrial Case Study: MetroPT-3 Railway Compressor Telemetry")
    st.markdown(
        """
<div class="api-card">
<span class="method-badge">UNSUPERVISED ANOMALY & DRIFT</span>
<span class="endpoint-path">Porto Metro Air Production Unit (APU) Predictive Maintenance</span>
<p style="color:#CBD5E1; margin-top:8px; margin-bottom:0;">
In live industrial hardware, ground-truth labels do not arrive every second. DriftGuard uses <b>IsolationForest</b>
on multivariate pressure, temperature, and motor current sensors (<code>TP2</code>, <code>TP3</code>, <code>H1</code>,
<code>DV_pressure</code>, <code>Oil_temperature</code>, <code>Motor_current</code>) to flag compressor degradation early.
</p>
</div>
""",
        unsafe_allow_html=True,
    )

    data_files = list(Path("data").glob("**/*.csv")) if Path("data").exists() else []
    if not data_files:
        st.info(
            "💡 The 15M-row MetroPT-3 dataset is excluded from GitHub to keep cloud deployments lightweight. "
            "Use **Tab 1** to test live concept drift and auto-renewal on custom CSV streams, or clone the repo locally with the dataset to run the full sensor simulation."
        )
    else:
        st.write(f"Loaded local telemetry file: `{data_files[0].name}` (capped at {MAX_CLOUD_ROWS:,} rows for memory safety).")
        if st.button("▶️ Run Railway IsolationForest Drift Check", type="primary"):
            df_rail = pd.read_csv(data_files[0], nrows=MAX_CLOUD_ROWS)
            num_cols = df_rail.select_dtypes(include=[np.number]).columns.tolist()[:8]
            X_rail = df_rail[num_cols].dropna()
            cut = int(len(X_rail) * 0.3)
            iso = IsolationForest(n_estimators=60, contamination=0.02, random_state=42)
            iso.fit(X_rail.iloc[:cut])
            scores = -iso.score_samples(X_rail.iloc[cut:])
            st.line_chart(pd.Series(scores).rolling(200, min_periods=1).mean())
            st.success(f"Evaluated {len(X_rail):,} sensor readings across {len(num_cols)} telemetry channels.")

# ==============================================================================
# TAB 3: REST API & ARCHITECTURE GUIDE
# ==============================================================================
with tab3:
    st.subheader("🔌 Production REST API & MLOps Architecture (`api.py` + MLflow)")
    st.write(
        "For production backends running 24/7 that cannot upload `.pkl` files manually or expose private customer records, "
        "DriftGuard exposes a lightweight **FastAPI** microservice backed by **MLflow** experiment tracking:"
    )

    st.markdown(
        """
<div class="api-card">
<span class="method-badge">POST</span><span class="endpoint-path">/register</span>
<p style="color:#CBD5E1; margin:6px 0 0 0;">Registers a model identifier, version tag (<code>v1.0</code>), webhook callback URL, and healthy baseline validation errors.</p>
</div>
<div class="api-card">
<span class="method-badge">POST</span><span class="endpoint-path">/monitor</span>
<p style="color:#CBD5E1; margin:6px 0 0 0;">Streams batches of scalar prediction error scores into ADWIN. Returns <code>{"drift_detected": true}</code> and triggers automated retraining webhooks when accuracy drops.</p>
</div>
<div class="api-card">
<span class="method-badge">POST</span><span class="endpoint-path">/renew</span>
<p style="color:#CBD5E1; margin:6px 0 0 0;">Promotes the retrained replacement model (<code>v2.0</code>), recalibrates ADWIN baselines, and logs full lineage metrics to MLflow.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.code(
        """# Example: Integrating any external Python ML service with DriftGuard API
import requests

DRIFTGUARD_URL = "https://driftguard-api-3j4s.onrender.com"

# 1. Register baseline validation errors once after training (no model weights or raw data sent)
requests.post(f"{DRIFTGUARD_URL}/register", json={
    "project_id": "fraud-detector-prod",
    "model_version": "v1.0",
    "baseline_scores": [0.02, 0.03, 0.02, 0.04, 0.03, 0.02, 0.03, 0.04, 0.02, 0.03]
})

# 2. Stream live prediction errors in production
resp = requests.post(f"{DRIFTGUARD_URL}/monitor", json={
    "project_id": "fraud-detector-prod",
    "scores": [0.03, 0.04, 0.72, 0.81, 0.79]
}).json()

if resp["drift_detected"]:
    print("🚨 Concept drift detected! Triggering automated retraining pipeline...")
    # 3. After retraining your model locally, promote the new version:
    requests.post(f"{DRIFTGUARD_URL}/renew", json={
        "project_id": "fraud-detector-prod",
        "new_model_version": "v2.0",
        "new_baseline_scores": [0.02, 0.03, 0.02, 0.03, 0.02, 0.03, 0.02, 0.03, 0.02, 0.03]
    })
""",
        language="python",
    )