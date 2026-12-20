from src import config
from src.fetcher import fetch_historical_weather, fetch_live_and_forecast
from src.processor import (
    clean_weather_dataframe,
    map_weather_code_to_state,
    save_historical_cache,
)
from src.markov import (
    build_transition_counts,
    build_transition_matrix,
    compute_stationary_distribution,
    predict_next_days,
)
from src.evaluator import update_prediction_log, compute_accuracy_summary
from src.reporter import (
    plot_transition_heatmap,
    plot_7day_forecast,
    build_live_markdown,
    update_readme,
)


def run_pipeline() -> None:
    print(f"=== Starting {config.CITY_NAME} Markov Weather Pipeline ===")

    # 1. Extract (with automatic offline fallback)
    raw_hist = fetch_historical_weather()
    current_weather, _ = fetch_live_and_forecast()
    offline_mode = current_weather is None

    # 2. Validate, clean, and cache historical data
    hist_df = clean_weather_dataframe(raw_hist)
    save_historical_cache(hist_df)

    # 3. Determine today's starting state (v0)
    if current_weather is not None:
        current_state = map_weather_code_to_state(current_weather["weather_code"])
        current_temp = float(current_weather["temperature_2m"])
    else:
        # Offline fallback: start from the latest recorded day in the CSV
        current_state = str(hist_df["state"].iloc[-1])
        current_temp = float(hist_df["temperature_2m_mean"].iloc[-1])

    print(f"[main] Current state (v0): {current_state} | Temp: {current_temp:.1f} °C")

    # 4. Run Markov Chain math
    counts_df = build_transition_counts(hist_df["state"])
    P_df = build_transition_matrix(counts_df)
    stationary_s = compute_stationary_distribution(P_df)
    forecast_df = predict_next_days(P_df, current_state, days=config.FORECAST_DAYS)

    # 5. Update prediction log and compute rolling accuracy
    log_df = update_prediction_log(forecast_df, hist_df)
    accuracy_summary = compute_accuracy_summary(log_df)

    # 6. Generate charts and update README.md
    plot_transition_heatmap(P_df)
    plot_7day_forecast(forecast_df, current_state)

    live_md = build_live_markdown(
        current_state=current_state,
        current_temp=current_temp,
        P_df=P_df,
        stationary_s=stationary_s,
        forecast_df=forecast_df,
        accuracy_summary=accuracy_summary,
        data_rows=len(hist_df),
        offline_mode=offline_mode,
    )
    update_readme(live_md)

    print("=== Pipeline completed successfully! ===")


if __name__ == "__main__":
    run_pipeline()