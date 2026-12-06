import os

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import json
import sqlite3
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from river.drift import ADWIN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import FAILURE_INTERVALS
from src.features import SHORT_WINDOW

METADATA_COLS = {"timestamp", "failure_id", "is_failure", "split", "dt_seconds", "session_id"}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in METADATA_COLS]


def compute_normalized_risk(raw_scores: np.ndarray, reference_raw: np.ndarray) -> np.ndarray:
    """Scale raw anomaly scores so reference healthy median = 0.0 and 99th pct = 1.0."""
    med = float(np.median(reference_raw))
    p99 = float(np.quantile(reference_raw, 0.99))
    scale = max(p99 - med, 1e-6)
    return ((raw_scores - med) / scale).astype(np.float32)


def train_and_score_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_mask: pd.Series,
    n_estimators: int = 150,
    max_samples: int = 16384,
    baseline_quantile: float = 0.995,
) -> tuple[Pipeline, np.ndarray, np.ndarray, float]:
    """Fit an unsupervised IsolationForest on a healthy reference window and score all rows."""
    X_all = df[feature_cols].to_numpy(dtype=np.float32)
    X_train = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float32)

    pipeline = Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=n_estimators,
                    max_samples=min(max_samples, len(X_train)),
                    contamination=0.01,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train)

    raw_all = -pipeline.decision_function(X_all)
    raw_ref = raw_all[train_mask.to_numpy()]
    norm_scores = compute_normalized_risk(raw_all, raw_ref)

    temp = pd.DataFrame({"session_id": df["session_id"], "score": norm_scores})
    smoothed = (
        temp.groupby("session_id", sort=False)["score"]
        .rolling(window=SHORT_WINDOW, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .to_numpy(dtype=np.float32)
    )

    threshold = float(np.quantile(smoothed[train_mask.to_numpy()], baseline_quantile))
    alerts = (smoothed >= threshold).astype(np.int8)
    return pipeline, smoothed, alerts, threshold


def detect_online_drift(
    timestamps: pd.Series,
    scores: np.ndarray,
    delta: float = 0.002,
    cooldown_steps: int = 360,
) -> pd.DataFrame:
    """Stream smoothed risk scores through ADWIN to detect statistically significant shifts."""
    adwin = ADWIN(delta=delta)
    events = []
    steps_since_last = cooldown_steps

    ts_values = timestamps.to_numpy()
    for i, val in enumerate(scores):
        adwin.update(float(val))
        steps_since_last += 1
        if adwin.drift_detected and steps_since_last >= cooldown_steps:
            prev_mean = float(np.mean(scores[max(0, i - 360) : i])) if i > 0 else float(val)
            curr_mean = float(np.mean(scores[i : min(len(scores), i + 90)]))
            events.append(
                {
                    "drift_index": int(i),
                    "timestamp": pd.Timestamp(ts_values[i]),
                    "pre_drift_score": round(prev_mean, 4),
                    "post_drift_score": round(curr_mean, 4),
                    "delta_shift": round(curr_mean - prev_mean, 4),
                }
            )
            steps_since_last = 0

    return pd.DataFrame(events)


def evaluate_stream_metrics(
    df_slice: pd.DataFrame, score_col: str, alert_col: str, model_version: str
) -> dict:
    y_true = df_slice["is_failure"].to_numpy()
    y_score = df_slice[score_col].to_numpy()
    y_pred = df_slice[alert_col].to_numpy()

    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    false_alarm_rate = float(y_pred[y_true == 0].mean())

    return {
        "model_version": model_version,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
    }


def evaluate_failures(df_stream: pd.DataFrame) -> pd.DataFrame:
    """Compare v1 vs. drift-renewed v2 detection recall and early warning lead times."""
    rows = []
    for idx, (name, start_s, end_s) in enumerate(FAILURE_INTERVALS, start=1):
        start_ts = pd.Timestamp(start_s)
        fail_slice = df_stream[df_stream["failure_id"] == idx]

        # Use renewed model alerts after May 16 renewal cutoff; v1 before that
        active_alert_col = "is_alert_renewed" if start_ts >= pd.Timestamp("2020-05-16") else "is_alert_v1"
        active_score_col = "risk_score_renewed_15m" if start_ts >= pd.Timestamp("2020-05-16") else "risk_score_v1_15m"

        recall = float(fail_slice[active_alert_col].mean()) if len(fail_slice) > 0 else 0.0
        peak_score = float(fail_slice[active_score_col].max()) if len(fail_slice) > 0 else 0.0

        pre_window = df_stream[
            (df_stream["timestamp"] >= start_ts - pd.Timedelta(hours=24))
            & (df_stream["timestamp"] < start_ts)
            & (df_stream[active_alert_col] == 1)
        ]
        lead_hours = (
            round((start_ts - pre_window["timestamp"].iloc[0]).total_seconds() / 3600.0, 2)
            if len(pre_window) > 0
            else 0.0
        )

        rows.append(
            {
                "failure_name": name,
                "active_model": "v2-renewed" if active_alert_col == "is_alert_renewed" else "v1-initial",
                "start_time": start_s,
                "end_time": end_s,
                "failure_rows": int(len(fail_slice)),
                "detection_recall": round(recall, 4),
                "peak_risk_score": round(peak_score, 3),
                "early_warning_hours": lead_hours,
            }
        )
    return pd.DataFrame(rows)


def save_state_to_sqlite(
    db_path: str | Path,
    model_comparison_df: pd.DataFrame,
    failure_df: pd.DataFrame,
    drift_df: pd.DataFrame,
) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        model_comparison_df.to_sql("model_versions", conn, if_exists="replace", index=False)
        failure_df.to_sql("failure_metrics", conn, if_exists="replace", index=False)
        drift_df.to_sql("drift_events", conn, if_exists="replace", index=False)


def run_detection_pipeline(
    parquet_path: str | Path = "data/processed/metropt3_features.parquet",
    scored_output_path: str | Path = "data/processed/scored_timeline.parquet",
    n_estimators: int = 150,
    max_samples: int = 16384,
    baseline_quantile: float = 0.995,
    adwin_delta: float = 0.002,
) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    db_path = os.getenv("APP_DB_PATH", "/app/app_state/driftguard.db")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("DriftGuard-MetroPT3")

    print("1. Loading engineered feature dataset...")
    df = pd.read_parquet(parquet_path)
    feature_cols = get_feature_columns(df)

    # --- PHASE 1: INITIAL MODEL (v1) ON FEB-MAR BASELINE ---
    v1_train_mask = (df["split"] == "baseline") & (df["is_failure"] == 0)
    print(f"2. Training Initial Model (v1) on {int(v1_train_mask.sum()):,} healthy baseline rows...")
    v1_pipe, v1_scores, v1_alerts, v1_thresh = train_and_score_model(
        df, feature_cols, v1_train_mask, n_estimators, max_samples, baseline_quantile
    )
    df["risk_score_v1_15m"] = v1_scores
    df["is_alert_v1"] = v1_alerts

    # --- PHASE 2: ONLINE DRIFT MONITORING (ADWIN) ---
    stream_mask = df["split"] == "stream"
    print("3. Running ADWIN online concept drift monitor across post-baseline stream...")
    drift_df = detect_online_drift(
        timestamps=df.loc[stream_mask, "timestamp"].reset_index(drop=True),
        scores=df.loc[stream_mask, "risk_score_v1_15m"].to_numpy(),
        delta=adwin_delta,
        cooldown_steps=360,
    )

    # --- PHASE 3: AUTOMATED MODEL RENEWAL (v2) AFTER POST-MAINTENANCE DRIFT ---
    v2_train_mask = (
        (df["timestamp"] >= pd.Timestamp("2020-05-01 00:00:00"))
        & (df["timestamp"] <= pd.Timestamp("2020-05-15 23:59:59"))
        & (df["is_failure"] == 0)
    )
    print(f"4. Drift detected ({len(drift_df)} events) -> Retraining Renewed Model (v2) on {int(v2_train_mask.sum()):,} post-maintenance rows...")
    v2_pipe, v2_scores, v2_alerts, v2_thresh = train_and_score_model(
        df, feature_cols, v2_train_mask, n_estimators, max_samples, baseline_quantile
    )
    df["risk_score_renewed_15m"] = v2_scores
    df["is_alert_renewed"] = v2_alerts

    post_renewal_df = df[df["timestamp"] >= pd.Timestamp("2020-05-16 00:00:00")].copy()
    v1_post_metrics = evaluate_stream_metrics(post_renewal_df, "risk_score_v1_15m", "is_alert_v1", "v1-initial (stale)")
    v1_post_metrics["alert_threshold"] = round(v1_thresh, 4)
    v1_post_metrics["train_rows"] = int(v1_train_mask.sum())

    v2_post_metrics = evaluate_stream_metrics(post_renewal_df, "risk_score_renewed_15m", "is_alert_renewed", "v2-renewed (retrained)")
    v2_post_metrics["alert_threshold"] = round(v2_thresh, 4)
    v2_post_metrics["train_rows"] = int(v2_train_mask.sum())

    comparison_df = pd.DataFrame([v1_post_metrics, v2_post_metrics])
    failure_df = evaluate_failures(df[stream_mask].reset_index(drop=True))

    print("5. Logging Initial (v1) and Renewed (v2) models to MLflow...")
    with mlflow.start_run(run_name="v1-initial-baseline") as run_v1:
        mlflow.log_params({"stage": "initial", "train_window": "2020-02-01..2020-03-31", "n_estimators": n_estimators})
        mlflow.log_metrics({k: v for k, v in v1_post_metrics.items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(
            v1_pipe,
            name="model_v1",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        comparison_df.loc[0, "mlflow_run_id"] = run_v1.info.run_id

    with mlflow.start_run(run_name="v2-drift-renewed") as run_v2:
        mlflow.log_params({"stage": "renewed_after_drift", "train_window": "2020-05-01..2020-05-15", "n_estimators": n_estimators, "adwin_delta": adwin_delta})
        mlflow.log_metrics({k: v for k, v in v2_post_metrics.items() if isinstance(v, (int, float))})
        mlflow.log_text(failure_df.to_json(orient="records", indent=2), "failure_breakdown.json")
        if len(drift_df) > 0:
            mlflow.log_text(drift_df.to_csv(index=False), "adwin_drift_events.csv")
        mlflow.sklearn.log_model(
            v2_pipe,
            name="model_v2_renewed",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        comparison_df.loc[1, "mlflow_run_id"] = run_v2.info.run_id

    keep_cols = [
        "timestamp",
        "split",
        "session_id",
        "failure_id",
        "is_failure",
        "TP2",
        "TP3",
        "H1",
        "DV_pressure",
        "Reservoirs",
        "Motor_current",
        "Oil_temperature",
        "COMP",
        "risk_score_v1_15m",
        "is_alert_v1",
        "risk_score_renewed_15m",
        "is_alert_renewed",
    ]
    out_path = Path(scored_output_path)
    df[keep_cols].to_parquet(out_path, index=False)
    save_state_to_sqlite(db_path, comparison_df, failure_df, drift_df)

    print("\n=== MODEL RENEWAL COMPARISON (POST-MAY 16 STREAM) ===")
    print(comparison_df.to_string(index=False))
    print("\n=== PER-FAILURE EVALUATION ===")
    print(failure_df.to_string(index=False))
    print(f"\nDetected {len(drift_df)} ADWIN concept drift events. Saved state to {db_path}")


if __name__ == "__main__":
    run_detection_pipeline()
