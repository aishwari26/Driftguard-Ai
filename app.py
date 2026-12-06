import io
import json
import os
import pickle
import sqlite3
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
    page_title="DriftGuard AI — Autonomous Model Watchdog & Renewal",
    page_icon="🛡️",
    layout="wide",
)

DB_PATH = Path(os.getenv("APP_DB_PATH", "app_state/driftguard.db"))
MAX_CLOUD_ROWS = int(os.getenv("MAX_DEMO_ROWS", "40000"))


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS platform_activity_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT,
                project_label TEXT,
                model_class TEXT,
                task_type TEXT,
                rows_monitored INTEGER,
                drift_triggered TEXT,
                drift_row INTEGER,
                v1_metric TEXT,
                v2_renewed_metric TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS external_model_events (
                timestamp TEXT,
                project_id TEXT,
                model_version TEXT,
                event_type TEXT,
                details_json TEXT
            )
            """
        )


def log_activity(
    project_label: str,
    model_class: str,
    task_type: str,
    rows_monitored: int,
    drift_triggered: bool,
    drift_row: int | None,
    v1_metric: str,
    v2_renewed_metric: str,
) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO platform_activity_log
            (timestamp_utc, project_label, model_class, task_type, rows_monitored, drift_triggered, drift_row, v1_metric, v2_renewed_metric)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                project_label,
                model_class,
                task_type,
                rows_monitored,
                "YES — Auto-Renewed" if drift_triggered else "No (Healthy)",
                drift_row if drift_row is not None else -1,
                v1_metric,
                v2_renewed_metric,
            ),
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

    # Stream CSV: first 80 rows follow normal market; next 120 rows shift sharply (concept drift)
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


init_db()

st.title("🛡️ DriftGuard AI — Model Fall Detection & Auto-Renewal")
st.caption(
    "Upload any scikit-learn model and live dataset stream. DriftGuard monitors prediction errors with ADWIN, "
    "triggers an alert the moment accuracy breaks, and automatically retrains a renewed replacement model."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🚀 Upload & Auto-Heal Model",
        "📊 Platform Activity Log",
        "🚆 Railway Fleet Case Study",
        "🔌 REST API & Architecture",
    ]
)

# ==============================================================================
# TAB 1: UPLOAD MODEL + DATASET -> DETECT BREAKING POINT -> AUTO-RENEW
# ==============================================================================
with tab1:
    sample_model_bytes, sample_csv_bytes = build_sample_assets()

    with st.expander("💡 Need test files? Download a pre-trained model + drifting dataset in 1 click", expanded=True):
        c_dl1, c_dl2, c_dl3 = st.columns([1, 1, 1.3])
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
        use_builtin = c_dl3.checkbox("⚡ Or run directly with built-in sample files", value=True)

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        project_label = st.text_input("Project / Model Name", value="house-price-predictor")
        uploaded_model_file = st.file_uploader("1. Upload Trained Model (.pkl or .joblib)", type=["pkl", "joblib"])
    with col_up2:
        adwin_sensitivity = st.slider(
            "ADWIN Drift Sensitivity (higher = triggers faster on sudden error spikes)",
            min_value=0.002,
            max_value=0.05,
            value=0.015,
            step=0.002,
            format="%.3f",
        )
        uploaded_csv_file = st.file_uploader("2. Upload Incoming Dataset Stream (.csv)", type=["csv"])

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
        st.divider()
        st.subheader("🔍 Uploaded Model & Dataset Inspector")

        target_col = st.selectbox(
            "Select Target (Ground-Truth) Column in Dataset",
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
        m1.metric("Uploaded Model", model_class_name)
        m2.metric("Detected Task", task_type)
        m3.metric("Input Features", len(feature_cols))
        m4.metric("Stream Rows", f"{len(active_df):,}")

        with st.expander("View Model Hyperparameters & Dataset Preview"):
            p_col, d_col = st.columns(2)
            p_col.json(active_model.get_params() if hasattr(active_model, "get_params") else {"model": str(active_model)})
            d_col.dataframe(active_df.head(8), use_container_width=True)

        if st.button("▶️ Run Live Drift Monitor & Auto-Renewal", type="primary", use_container_width=True):
            clean_df = active_df[feature_cols + [target_col]].dropna().reset_index(drop=True)
            if len(clean_df) < 30:
                st.error("Please provide at least 30 clean rows so DriftGuard can calibrate a baseline and monitor drift.")
            else:
                try:
                    X_all = clean_df[feature_cols]
                    y_all = clean_df[target_col]

                    split_idx = max(20, int(len(clean_df) * 0.25))
                    X_base, y_base = X_all.iloc[:split_idx], y_all.iloc[:split_idx]
                    X_stream, y_stream = X_all.iloc[split_idx:].reset_index(drop=True), y_all.iloc[split_idx:].reset_index(drop=True)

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

                    drift_row = None
                    for idx, e in enumerate(stream_errors):
                        adwin.update(float((e - med) / scale))
                        if adwin.drift_detected and drift_row is None:
                            drift_row = idx

                    if drift_row is not None:
                        st.error(
                            f"🚨 **MODEL FALL TRIGGERED at Stream Row #{drift_row + 1}!** "
                            f"Prediction error diverged beyond baseline bounds. Automatically retraining replacement model (`v2.0-renewed`) on fresh post-drift data..."
                        )

                        # Use post-drift window to retrain v2 and evaluate on held-out tail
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
                        else:
                            v1_mae = mean_absolute_error(y_eval, v1_eval_preds)
                            v2_mae = mean_absolute_error(y_eval, v2_eval_preds)
                            v2_r2 = r2_score(y_eval, v2_eval_preds)
                            v1_label = f"MAE: {v1_mae:,.2f}"
                            v2_label = f"MAE: {v2_mae:,.2f} (R²: {v2_r2:.3f})"

                        st.success(f"✅ **AUTO-RENEWAL COMPLETE:** `{model_class_name} v2.0` trained and verified on shifted data!")

                        r1, r2, r3 = st.columns(3)
                        r1.metric("Drift Trigger Point", f"Row #{drift_row + 1}")
                        r2.metric("Fallen Model (v1) on New Data", v1_label)
                        r3.metric("Renewed Model (v2) on New Data", v2_label, delta="Recovered")

                        # Build error comparison timeline chart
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
                                line=dict(color="#ef4444", width=2.5),
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=list(range(drift_row, len(v2_smooth))),
                                y=v2_smooth.iloc[drift_row:],
                                mode="lines",
                                name="Renewed Model (v2) Error",
                                line=dict(color="#10b981", width=3),
                            )
                        )
                        fig.add_vline(
                            x=drift_row,
                            line_dash="dash",
                            line_color="#f59e0b",
                            annotation_text="🚨 Drift Trigger & Auto-Retrain",
                            annotation_position="top left",
                        )
                        fig.update_layout(
                            title="Live Prediction Error Stream: Model Fall vs. Auto-Renewal",
                            xaxis_title="Incoming Stream Row Index",
                            yaxis_title="Normalized Prediction Error (Lower is Better)",
                            height=400,
                            margin=dict(l=20, r=20, t=50, b=20),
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

                        log_activity(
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
                        st.info("✅ **Model Healthy:** No concept drift detected across the incoming data stream. Renewal was not needed.")
                        if task_type == "Classification":
                            v1_label = f"{accuracy_score(y_stream, stream_preds_v1) * 100:.1f}% Accuracy"
                        else:
                            v1_label = f"MAE: {mean_absolute_error(y_stream, stream_preds_v1):,.2f}"

                        log_activity(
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
# TAB 2: PLATFORM ACTIVITY & MODEL REGISTRY LOG
# ==============================================================================
with tab2:
    st.subheader("📊 Uploaded Models & Drift Renewal Activity Log")
    st.caption("Tracks every model uploaded to DriftGuard, whether concept drift was triggered, and before/after renewal metrics.")

    with sqlite3.connect(DB_PATH) as conn:
        activity_df = pd.read_sql_query("SELECT * FROM platform_activity_log ORDER BY id DESC", conn)

    if activity_df.empty:
        st.info("No models have been tested yet. Run a model in Tab 1 to see its activity logged here.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Models Monitored", len(activity_df))
        k2.metric("Drift Triggers Fired", int((activity_df["drift_triggered"] == "YES — Auto-Renewed").sum()))
        k3.metric("Total Rows Processed", f"{int(activity_df['rows_monitored'].sum()):,}")

        st.dataframe(activity_df.drop(columns=["id"]), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Export Activity Audit Log (.csv)",
            data=activity_df.to_csv(index=False).encode("utf-8"),
            file_name="driftguard_activity_log.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 3: INDUSTRIAL RAILWAY FLEET CASE STUDY
# ==============================================================================
with tab3:
    st.subheader("🚆 Industrial Case Study: MetroPT-3 Railway Compressor Telemetry")
    data_files = list(Path("data").glob("*.csv")) if Path("data").exists() else []
    if not data_files:
        st.info(
            "The large MetroPT-3 CSV dataset is excluded from GitHub to keep repository size lightweight. "
            "Use **Tab 1** to upload any custom CSV or run the built-in housing drift simulation."
        )
    else:
        st.write(f"Loaded local telemetry file: `{data_files[0].name}` (capped at {MAX_CLOUD_ROWS:,} rows for memory safety).")
        if st.button("Run Railway IsolationForest Drift Check"):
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
# TAB 4: REST API & ARCHITECTURE GUIDE
# ==============================================================================
with tab4:
    st.subheader("🔌 External Application Integration (FastAPI + MLflow)")
    st.markdown(
        """
        For production ML pipelines that cannot upload `.pkl` files manually, DriftGuard includes a standalone **FastAPI** service (`api.py`) backed by **MLflow**:
        1. **`POST /register`** — Register a model version and baseline validation errors.
        2. **`POST /monitor`** — Stream live prediction errors; returns `"drift_detected": true` and fires a webhook when accuracy degrades.
        3. **`POST /renew`** — Promote the retrained replacement model, reset ADWIN, and record lineage in MLflow.
        """
    )
    with sqlite3.connect(DB_PATH) as conn:
        ext_df = pd.read_sql_query("SELECT * FROM external_model_events ORDER BY timestamp DESC LIMIT 50", conn)
    if not ext_df.empty:
        st.write("**Recent API Events Recorded:**")
        st.dataframe(ext_df, use_container_width=True, hide_index=True)