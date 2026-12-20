from datetime import datetime, timezone, timedelta
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless servers (GitHub Actions)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config



def plot_transition_heatmap(P_df: pd.DataFrame) -> None:
    """
    Save a heatmap PNG of the transition probability matrix P.
    """
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        P_df,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.8,
        cbar_kws={"label": "Transition Probability"},
        ax=ax,
    )
    ax.set_title(f"{config.CITY_NAME} Markov Transition Matrix (P)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tomorrow's State (t + 1)")
    ax.set_ylabel("Today's State (t)")

    plt.tight_layout()
    plt.savefig(config.HEATMAP_PATH, dpi=150)
    plt.close(fig)
    print(f"[reporter] Saved heatmap to {config.HEATMAP_PATH}.")


def plot_7day_forecast(forecast_df: pd.DataFrame, current_state: str) -> None:
    """
    Save a line chart showing 7-day Markov state probabilities starting from current_state.
    """
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    days = forecast_df["day_ahead"]

    for state in config.STATES:
        ax.plot(
            days,
            forecast_df[state] * 100.0,
            marker="o",
            linewidth=2.2,
            label=state,
        )

    ax.set_title(
        f"{config.CITY_NAME} 7-Day Markov Forecast (Starting from: {current_state})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Days Ahead (k)")
    ax.set_ylabel("Predicted Probability (%)")
    ax.set_xticks(days)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Weather State")

    plt.tight_layout()
    plt.savefig(config.FORECAST_PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"[reporter] Saved 7-day forecast plot to {config.FORECAST_PLOT_PATH}.")




def build_live_markdown(
    current_state: str,
    current_temp: float | None,
    P_df: pd.DataFrame,
    stationary_s: pd.Series,
    forecast_df: pd.DataFrame,
    accuracy_summary: dict,
    data_rows: int,
    offline_mode: bool = False,
) -> str:
    """
    Build the Markdown block injected between the live report markers in README.md.
    """
    pkt_now_dt = datetime.now(timezone(timedelta(hours=5)))
    pkt_now = pkt_now_dt.strftime("%Y-%m-%d %H:%M PKT")
    today_pkt = pkt_now_dt.date()

    status_badge = "Offline Fallback (Cached Data)" if offline_mode else "Live (Open-Meteo API)"
    temp_text = f"{current_temp:.1f} \u00b0C" if current_temp is not None else "N/A"

    state_icons = {
        "Sunny": "\u2600\ufe0f Sunny",
        "Cloudy": "\u2601\ufe0f Cloudy",
        "Rainy": "\U0001f327\ufe0f Rainy",
    }
    current_label = state_icons.get(current_state, current_state)

    if accuracy_summary["accuracy_pct"] is None:
        acc_text = "Pending first actual observation"
    else:
        acc_text = (
            f"{accuracy_summary['accuracy_pct']}% "
            f"({accuracy_summary['total_evaluated']} evaluated)"
        )

    forecast_rows = [
        "| Date | Day | Forecast | Sunny | Cloudy | Rainy | Confidence |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in forecast_df.iterrows():
        days_ahead = int(row["day_ahead"])
        target_date = today_pkt + timedelta(days=days_ahead)
        date_str = target_date.strftime("%b %d, %Y")
        day_str = target_date.strftime("%A")
        pred_label = state_icons.get(row["predicted_state"], row["predicted_state"])
        conf_pct = float(row["confidence"]) * 100.0

        forecast_rows.append(
            f"| {date_str} | {day_str} | **{pred_label}** | "
            f"{float(row['Sunny']) * 100.0:.1f}% | "
            f"{float(row['Cloudy']) * 100.0:.1f}% | "
            f"{float(row['Rainy']) * 100.0:.1f}% | "
            f"{conf_pct:.1f}% |"
        )
    forecast_table = "\n".join(forecast_rows)

    stat_text = " | ".join(
        f"**{state}:** {float(prob) * 100.0:.2f}%"
        for state, prob in stationary_s.items()
    )

    return f"""{config.REPORT_START_MARKER}
## Live Weather Report \u2014 {config.CITY_NAME}

* **Last Updated:** {pkt_now}
* **Data Source Status:** {status_badge}
* **Current State ($v_0$):** **{current_label}** ({temp_text})
* **Historical Training Size:** {data_rows} daily records
* **Rolling Prediction Accuracy:** {acc_text}

### Long-Run Stationary Distribution ($\\pi$)
{stat_text}

### 7-Day Markov Chain Forecast ($v_k = v_0 P^k$)
{forecast_table}

### Visuals
![Transition Matrix Heatmap](images/transition_heatmap.png)
![7-Day Forecast Probabilities](images/prediction_vs_actual.png)
{config.REPORT_END_MARKER}"""

def update_readme(live_markdown: str) -> None:
    """
    Replace only the section between REPORT_START_MARKER and REPORT_END_MARKER
    inside README.md. If markers do not exist yet, append them safely.
    """
    if config.README_PATH.exists():
        content = config.README_PATH.read_text(encoding="utf-8")
    else:
        content = f"# {config.CITY_NAME} Markov Chain Weather Model\n\n"

    start_idx = content.find(config.REPORT_START_MARKER)
    end_idx = content.find(config.REPORT_END_MARKER)

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        end_idx += len(config.REPORT_END_MARKER)
        updated = content[:start_idx] + live_markdown + content[end_idx:]
    else:
        updated = content.rstrip() + "\n\n" + live_markdown + "\n"

    config.README_PATH.write_text(updated, encoding="utf-8")
    print(f"[reporter] Updated live report inside {config.README_PATH}.")