from datetime import date, timedelta
import pandas as pd
import requests

from src import config


def fetch_historical_weather(start_date: str = config.HISTORY_START_DATE) -> pd.DataFrame:
    """
    Fetch daily historical weather for Multan from Open-Meteo Archive API.
    Stops at yesterday because today's full daily summary isn't complete yet.
    Falls back to cached CSV if the API call fails.
    """
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    params = {
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "start_date": start_date,
        "end_date": yesterday,
        "daily": "temperature_2m_mean,precipitation_sum,weather_code",
        "timezone": config.TIMEZONE,
    }

    try:
        response = requests.get(
            config.ARCHIVE_API_URL,
            params=params,
            timeout=config.API_TIMEOUT_SECONDS,
        )
        response.raise_for_status()  # Raises an error for 4xx/5xx HTTP status codes
        payload = response.json()

        df = pd.DataFrame(payload["daily"])
        print(f"[fetcher] Fetched {len(df)} historical days from Open-Meteo ({start_date} to {yesterday}).")
        return df

    except requests.RequestException as err:
        print(f"[fetcher] WARNING: Archive API failed ({err}). Trying offline cache...")
        if config.HISTORICAL_CSV.exists():
            df = pd.read_csv(config.HISTORICAL_CSV)
            print(f"[fetcher] Loaded {len(df)} cached rows from {config.HISTORICAL_CSV}.")
            return df
        raise RuntimeError(
            "No internet/API access AND no cached historical_weather.csv found yet."
        ) from err


def fetch_live_and_forecast() -> tuple[dict | None, pd.DataFrame | None]:
    """
    Fetch today's current weather and the next 7-day forecast from Open-Meteo.
    Returns (None, None) if offline so the rest of the pipeline can continue safely.
    """
    params = {
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "current": "temperature_2m,precipitation,weather_code",
        "daily": "temperature_2m_mean,precipitation_sum,weather_code",
        "forecast_days": config.FORECAST_DAYS,
        "timezone": config.TIMEZONE,
    }

    try:
        response = requests.get(
            config.FORECAST_API_URL,
            params=params,
            timeout=config.API_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()

        current = payload["current"]
        df_forecast = pd.DataFrame(payload["daily"])
        print(f"[fetcher] Fetched live weather & {len(df_forecast)}-day forecast for {config.CITY_NAME}.")
        return current, df_forecast

    except requests.RequestException as err:
        print(f"[fetcher] WARNING: Forecast API failed ({err}). Running in offline mode.")
        return None, None