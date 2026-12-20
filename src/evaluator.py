from datetime import date, timedelta
import pandas as pd

from src import config

LOG_COLUMNS = [
    "prediction_date",
    "target_date",
    "day_ahead",
    "predicted_state",
    "confidence",
    "actual_state",
    "is_correct",
]


def load_prediction_log() -> pd.DataFrame:
    """
    Load existing prediction log from CSV, or return an empty DataFrame
    with the expected schema if this is the very first run.
    """
    if config.PREDICTION_LOG_CSV.exists():
        df = pd.read_csv(config.PREDICTION_LOG_CSV)
        df["prediction_date"] = pd.to_datetime(df["prediction_date"]).dt.strftime("%Y-%m-%d")
        df["target_date"] = pd.to_datetime(df["target_date"]).dt.strftime("%Y-%m-%d")
        return df
    return pd.DataFrame(columns=LOG_COLUMNS)


def update_prediction_log(
    forecast_df: pd.DataFrame,
    historical_df: pd.DataFrame,
    run_date: date | None = None,
) -> pd.DataFrame:
    """
    1. Append today's 7-day forecast rows (avoiding duplicates for the same run_date).
    2. Match any pending target_date against actual states in historical_df.
    3. Save the updated log to data/prediction_log.csv.
    """
    if run_date is None:
        run_date = date.today()
    run_date_str = run_date.isoformat()

    log_df = load_prediction_log()

    # Step 1: Append today's predictions (idempotent: safe to run twice on the same day)
    new_rows = []
    for _, row in forecast_df.iterrows():
        day_ahead = int(row["day_ahead"])
        target_str = (run_date + timedelta(days=day_ahead)).isoformat()

        new_rows.append(
            {
                "prediction_date": run_date_str,
                "target_date": target_str,
                "day_ahead": day_ahead,
                "predicted_state": row["predicted_state"],
                "confidence": round(float(row["confidence"]), 4),
                "actual_state": None,
                "is_correct": None,
            }
        )

    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([log_df, new_df], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["prediction_date", "target_date"],
        keep="last",
    )

    # Step 2: Backfill actual_state from historical_df wherever available
    actual_lookup = dict(
        zip(
            pd.to_datetime(historical_df["time"]).dt.strftime("%Y-%m-%d"),
            historical_df["state"],
        )
    )

    for idx, row in combined.iterrows():
        target = row["target_date"]
        if pd.isna(row["actual_state"]) and target in actual_lookup:
            actual = actual_lookup[target]
            combined.at[idx, "actual_state"] = actual
            combined.at[idx, "is_correct"] = (row["predicted_state"] == actual)

    # Step 3: Save cleanly to CSV
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined = combined.sort_values(["prediction_date", "day_ahead"]).reset_index(drop=True)
    combined.to_csv(config.PREDICTION_LOG_CSV, index=False)
    print(f"[evaluator] Updated prediction log ({len(combined)} total rows).")
    return combined


def compute_accuracy_summary(log_df: pd.DataFrame) -> dict:
    """
    Calculate overall accuracy and total evaluated predictions.
    """
    evaluated = log_df.dropna(subset=["is_correct"])
    total_evaluated = len(evaluated)

    if total_evaluated == 0:
        return {
            "total_logged": len(log_df),
            "total_evaluated": 0,
            "accuracy_pct": None,
        }

    correct_count = int(evaluated["is_correct"].astype(bool).sum())
    accuracy_pct = round((correct_count / total_evaluated) * 100.0, 2)

    return {
        "total_logged": len(log_df),
        "total_evaluated": total_evaluated,
        "accuracy_pct": accuracy_pct,
    }