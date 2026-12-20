import numpy as np
import pandas as pd

from src.markov import (
    build_transition_counts,
    build_transition_matrix,
    compute_stationary_distribution,
    compute_stationary_power_iteration,
    predict_next_days,
)
from src.processor import clean_weather_dataframe


def test_markov_math_invariants() -> None:
    # A small 10-day sample slice — easy to verify by hand!
    sample = [
        "Sunny", "Sunny", "Cloudy", "Rainy", "Cloudy",
        "Sunny", "Sunny", "Sunny", "Cloudy", "Sunny",
    ]
    C = build_transition_counts(sample)
    P = build_transition_matrix(C)

    # 1. Total transitions must equal len(sample) - 1 (9 pairs from 10 days)
    assert C.to_numpy().sum() == len(sample) - 1, "Transition count mismatch!"

    # 2. Every row of P must sum to 1.0 (for observed states)
    row_sums = P.sum(axis=1)
    for state, total in row_sums.items():
        if C.loc[state].sum() > 0:
            assert np.isclose(total, 1.0), f"Row {state} sums to {total}, expected 1.0!"

    # 3. Stationary distribution via eig(P.T) must satisfy pi @ P == pi
    pi_eig = compute_stationary_distribution(P)
    pi_iter = compute_stationary_power_iteration(P)
    assert np.isclose(pi_eig.sum(), 1.0), "Stationary distribution does not sum to 1.0!"
    assert np.allclose(pi_eig.to_numpy() @ P.to_numpy(), pi_eig.to_numpy(), atol=1e-6), (
        "pi @ P != pi — check if P.T was used!"
    )
    assert np.allclose(pi_eig.to_numpy(), pi_iter.to_numpy(), atol=1e-4), (
        "Eigenvalue and power-iteration stationary distributions disagree!"
    )

    # 4. 7-day forecast probabilities must sum to 1.0 every day
    fc = predict_next_days(P, "Sunny", days=7)
    for _, row in fc.iterrows():
        prob_sum = row["Sunny"] + row["Cloudy"] + row["Rainy"]
        assert np.isclose(prob_sum, 1.0), f"Day {row['day_ahead']} probs sum to {prob_sum}!"

    print("[PASS] All Markov math invariants verified.")


def test_processor_deduplication_and_sorting() -> None:
    raw = pd.DataFrame(
        {
            "time": ["2026-12-02", "2026-12-01", "2026-12-02", "2026-12-03"],
            "temperature_2m_mean": [18.0, 17.5, 18.2, 16.0],
            "precipitation_sum": [0.0, 0.0, 0.0, 2.1],
            "weather_code": [0, 1, 0, None],  # Includes a duplicate date and a null code
        }
    )
    cleaned = clean_weather_dataframe(raw)
    assert len(cleaned) == 2, f"Expected 2 clean rows, got {len(cleaned)}"
    assert cleaned["time"].is_monotonic_increasing, "Dates are not sorted oldest -> newest!"
    print("[PASS] Processor deduplication, sorting, and null filtering verified.")


if __name__ == "__main__":
    test_markov_math_invariants()
    test_processor_deduplication_and_sorting()