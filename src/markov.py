import numpy as np
import pandas as pd

from src import config


def build_transition_counts(
    state_sequence: list[str] | pd.Series,
    states: list[str] = config.STATES,
) -> pd.DataFrame:
    """
    Count consecutive day-to-day state transitions (t -> t+1) to build count matrix C.
    Rows = current state (today), Columns = next state (tomorrow).
    """
    n = len(states)
    state_to_idx = {state: i for i, state in enumerate(states)}
    counts = np.zeros((n, n), dtype=int)

    seq = list(state_sequence)
    for today, tomorrow in zip(seq[:-1], seq[1:]):
        if today in state_to_idx and tomorrow in state_to_idx:
            i = state_to_idx[today]
            j = state_to_idx[tomorrow]
            counts[i, j] += 1

    return pd.DataFrame(counts, index=states, columns=states)


def build_transition_matrix(counts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize each row of count matrix C so that every row sums to 1.0,
    producing the transition probability matrix P.
    """
    counts = counts_df.to_numpy(dtype=float)
    row_sums = counts.sum(axis=1, keepdims=True)

    # Safe division: if a state was never observed (row sum = 0), avoid dividing by zero
    probabilities = np.divide(
        counts,
        row_sums,
        out=np.zeros_like(counts),
        where=row_sums != 0,
    )

    return pd.DataFrame(probabilities, index=counts_df.index, columns=counts_df.columns)


def compute_stationary_distribution(P_df: pd.DataFrame) -> pd.Series:
    """
    Compute the long-run stationary distribution pi such that pi @ P = pi and sum(pi) = 1.
    Uses eigenvalues of the TRANSPOSED matrix P.T.
    """
    P = P_df.to_numpy(dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(P.T)

    # Find the eigenvector whose eigenvalue is closest to 1
    idx = np.argmin(np.abs(eigenvalues - 1.0))
    stationary = np.real(eigenvectors[:, idx])

    # Normalize so all probabilities are positive and sum to 1.0
    stationary = np.abs(stationary)
    stationary = stationary / stationary.sum()

    return pd.Series(stationary, index=P_df.index, name="stationary_prob")


def compute_stationary_power_iteration(
    P_df: pd.DataFrame,
    steps: int = 200,
) -> pd.Series:
    """
    Cross-check stationary distribution using power iteration (v <- v @ P).
    Great for verifying eigenvalue results and teaching intuition!
    """
    P = P_df.to_numpy(dtype=float)
    n = P.shape[0]
    v = np.ones(n, dtype=float) / n  # Start with uniform distribution

    for _ in range(steps):
        v = v @ P

    return pd.Series(v, index=P_df.index, name="stationary_prob_iter")


def predict_next_days(
    P_df: pd.DataFrame,
    current_state: str,
    days: int = config.FORECAST_DAYS,
) -> pd.DataFrame:
    """
    Given today's state (one-hot vector v0), compute predicted state probabilities
    for k = 1..days using v_k = v_0 @ P^k.
    """
    states = list(P_df.index)
    if current_state not in states:
        raise ValueError(f"Unknown current state '{current_state}'. Expected one of {states}.")

    # Build one-hot starting vector v0 (e.g., [1, 0, 0] if Sunny)
    v = np.zeros(len(states), dtype=float)
    v[states.index(current_state)] = 1.0

    P = P_df.to_numpy(dtype=float)
    rows = []

    for day in range(1, days + 1):
        v = v @ P  # Step forward 1 day (equivalent to v0 @ P^day)
        predicted_state = states[int(np.argmax(v))]
        rows.append(
            {
                "day_ahead": day,
                **{s: float(v[i]) for i, s in enumerate(states)},
                "predicted_state": predicted_state,
                "confidence": float(np.max(v)),
            }
        )

    return pd.DataFrame(rows)