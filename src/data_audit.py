from pathlib import Path
import pandas as pd
from src.config import ALL_SENSORS, ANALOGUE_SENSORS, FAILURE_INTERVALS, PROVISIONAL_BASELINE_END


def audit_metropt3(csv_path: str | Path) -> None:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download UCI MetroPT-3 (ID 791) and place the CSV there."
        )

    print("=== 1. LOADING & SCHEMA AUDIT ===")
    df = pd.read_csv(path)
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    missing_sensors = [c for c in ALL_SENSORS if c not in df.columns]
    if missing_sensors:
        raise ValueError(f"Expected sensor columns missing: {missing_sensors}")

    print(f"Total records: {len(df):,}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"Time span: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Total missing values across sensors: {int(df[ALL_SENSORS].isna().sum().sum())}")
    print(f"Duplicate timestamps: {int(df['timestamp'].duplicated().sum())}")

    print("\n=== 2. EMPIRICAL SAMPLING INTERVAL AUDIT ===")
    deltas = df["timestamp"].diff().dropna().dt.total_seconds()
    print(f"Min interval:    {deltas.min():.2f}s")
    print(f"Median interval: {deltas.median():.2f}s (~{1.0 / deltas.median():.3f} Hz)")
    print(f"95th percentile: {deltas.quantile(0.95):.2f}s")
    print(f"Max gap:         {deltas.max():.2f}s ({deltas.max() / 3600.0:.2f} hours)")
    print("Top 5 most common intervals (seconds):")
    for sec, count in deltas.value_counts().head(5).items():
        print(f"  {sec:>6.1f}s : {count:,} transitions")

    print("\n=== 3. DOCUMENTED FAILURE INTERVALS AUDIT ===")
    df["failure_id"] = 0
    for idx, (name, start_s, end_s) in enumerate(FAILURE_INTERVALS, start=1):
        start_ts, end_ts = pd.Timestamp(start_s), pd.Timestamp(end_s)
        mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
        df.loc[mask, "failure_id"] = idx
        duration_hrs = (end_ts - start_ts).total_seconds() / 3600.0
        print(f"  {name}: {start_s} -> {end_s} ({duration_hrs:.1f} hrs | {int(mask.sum()):,} rows)")

    baseline_mask = (df["timestamp"] <= pd.Timestamp(PROVISIONAL_BASELINE_END)) & (
        df["failure_id"] == 0
    )
    print(f"\nProvisional baseline window (<= {PROVISIONAL_BASELINE_END}): {int(baseline_mask.sum()):,} rows")
    print(f"Post-baseline monitoring stream rows: {int((~baseline_mask).sum()):,} rows")

    print("\n=== 4. ANALOGUE SENSOR SUMMARY (PROVISIONAL BASELINE VS. FAILURES) ===")
    base_means = df.loc[baseline_mask, ANALOGUE_SENSORS].mean()
    fail_means = df.loc[df["failure_id"] > 0, ANALOGUE_SENSORS].mean()
    summary = pd.DataFrame(
        {
            "baseline_mean": base_means.round(3),
            "failure_mean": fail_means.round(3),
            "baseline_std": df.loc[baseline_mask, ANALOGUE_SENSORS].std().round(3),
        }
    )
    print(summary.to_string())


if __name__ == "__main__":
    audit_metropt3("data/raw/MetroPT3(AirCompressor).csv")