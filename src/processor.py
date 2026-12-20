import pandas as pd

from src import config


def map_weather_code_to_state(code: float | int) -> str:
    """
    Map a numeric WMO weather code from Open-Meteo into one of 3 discrete Markov states.
    """
    code = int(code)
    if code in (0, 1):
        return "Sunny"       # Clear sky, mainly clear
    elif code in (2, 3, 45, 48):
        return "Cloudy"      # Partly cloudy, overcast, fog
    else:
        return "Rainy"       # Drizzle, rain, showers, thunderstorms


def clean_weather_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate a raw Open-Meteo daily weather DataFrame:
      1. Ensure required columns exist
      2. Parse 'time' as datetime
      3. Drop rows with missing weather_code
      4. Deduplicate dates (keeping latest) and sort chronologically
      5. Add the discrete 'state' column
    """
    required_cols = {"time", "temperature_2m_mean", "precipitation_sum", "weather_code"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    cleaned = df.copy()
    cleaned["time"] = pd.to_datetime(cleaned["time"])

    # Drop any days where Open-Meteo returned null weather_code
    cleaned = cleaned.dropna(subset=["weather_code"])

    # Remove duplicate dates and sort strictly oldest -> newest
    cleaned = (
        cleaned.drop_duplicates(subset=["time"], keep="last")
        .sort_values("time")
        .reset_index(drop=True)
    )

    cleaned["state"] = cleaned["weather_code"].apply(map_weather_code_to_state)
    return cleaned


def save_historical_cache(df: pd.DataFrame) -> None:
    """
    Save cleaned historical data to data/historical_weather.csv.
    """
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.HISTORICAL_CSV, index=False)
    print(f"[processor] Saved {len(df)} clean historical rows to {config.HISTORICAL_CSV}.")