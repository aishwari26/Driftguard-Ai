from pathlib import Path
import numpy as np
import pandas as pd
from src.config import (
    ALL_SENSORS,
    ANALOGUE_SENSORS,
    FAILURE_INTERVALS,
    PROVISIONAL_BASELINE_END,
)

# At 10s median cadence: 90 samples = 15 min, 360 samples = 1 hour
SHORT_WINDOW = 90
LONG_WINDOW = 360
SESSION_GAP_SECONDS = 300.0  # >5 min gap starts a new operational session


def label_failures(df: pd.DataFrame) -> pd.DataFrame:
    df["failure_id"] = 0
    for idx, (_, start_s, end_s) in enumerate(FAILURE_INTERVALS, start=1):
        mask = (df["timestamp"] >= pd.Timestamp(start_s)) & (
            df["timestamp"] <= pd.Timestamp(end_s)
        )
        df.loc[mask, "failure_id"] = idx
    df["is_failure"] = (df["failure_id"] > 0).astype(np.int8)
    return df


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 1. Operational session segmentation across train downtime gaps
    dt_seconds = df["timestamp"].diff().dt.total_seconds().fillna(10.0)
    df["dt_seconds"] = dt_seconds.clip(lower=1.0, upper=SESSION_GAP_SECONDS).astype(np.float32)
    df["session_id"] = (dt_seconds > SESSION_GAP_SECONDS).cumsum().astype(np.int32)

    # 2. Domain-informed cross-sensor physics features
    df["TP3_minus_Reservoirs"] = (df["TP3"] - df["Reservoirs"]).astype(np.float32)
    df["TP2_minus_H1"] = (df["TP2"] - df["H1"]).astype(np.float32)
    df["thermal_load_index"] = (df["Motor_current"] * df["Oil_temperature"]).astype(np.float32)

    feature_cols: list[str] = list(ALL_SENSORS) + [
        "TP3_minus_Reservoirs",
        "TP2_minus_H1",
        "thermal_load_index",
    ]

    # 3. Session-isolated rolling features (prevents leakage across multi-hour stops)
    grouped = df.groupby("session_id", sort=False)

    for col in ANALOGUE_SENSORS:
        short_roll = grouped[col].rolling(window=SHORT_WINDOW, min_periods=1)
        long_roll = grouped[col].rolling(window=LONG_WINDOW, min_periods=1)

        s_mean = short_roll.mean().reset_index(level=0, drop=True).astype(np.float32)
        s_std = short_roll.std().fillna(0.0).reset_index(level=0, drop=True).astype(np.float32)
        l_mean = long_roll.mean().reset_index(level=0, drop=True).astype(np.float32)

        df[f"{col}_mean_15m"] = s_mean
        df[f"{col}_std_15m"] = s_std
        df[f"{col}_mean_1h"] = l_mean
        feature_cols.extend([f"{col}_mean_15m", f"{col}_std_15m", f"{col}_mean_1h"])

    # Compressor intake duty cycle & thermal drift rate
    df["COMP_duty_15m"] = (
        grouped["COMP"].rolling(window=SHORT_WINDOW, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
    )
    df["COMP_duty_1h"] = (
        grouped["COMP"].rolling(window=LONG_WINDOW, min_periods=1).mean().reset_index(level=0, drop=True).astype(np.float32)
    )
    df["oil_temp_rise_1h"] = (df["Oil_temperature"] - df["Oil_temperature_mean_1h"]).astype(np.float32)

    feature_cols.extend(["COMP_duty_15m", "COMP_duty_1h", "oil_temp_rise_1h"])

    # Cast raw sensor columns to float32 to keep memory footprint lean
    for col in ALL_SENSORS:
        df[col] = df[col].astype(np.float32)

    return df, feature_cols


def build_feature_dataset(
    raw_csv_path: str | Path = "data/raw/MetroPT3(AirCompressor).csv",
    output_parquet_path: str | Path = "data/processed/metropt3_features.parquet",
) -> None:
    raw_path = Path(raw_csv_path)
    out_path = Path(output_parquet_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading raw MetroPT-3 CSV...")
    df = pd.read_csv(raw_path)
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print("Labeling documented failure intervals & baseline split...")
    df = label_failures(df)
    baseline_cutoff = pd.Timestamp(PROVISIONAL_BASELINE_END)
    df["split"] = np.where(df["timestamp"] <= baseline_cutoff, "baseline", "stream")

    print("Engineering session-isolated rolling & physics features...")
    df, feature_cols = engineer_features(df)

    df.to_parquet(out_path, index=False)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(df):,} rows x {len(df.columns)} cols ({len(feature_cols)} model features)")
    print(f"Output: {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    build_feature_dataset()