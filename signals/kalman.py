"""
Kalman filter for dynamic hedge ratio estimation.

Why Kalman over rolling OLS?
  Rolling OLS uses a fixed window (arbitrary) and weights all observations equally.
  The Kalman filter treats the hedge ratio as a latent state that evolves over time,
  updating the estimate optimally given observation noise — no window to choose.

State space model:
  Observation: y_t = β_t * x_t + α_t + ε_t    (ε ~ N(0, R))
  State:       [α_t, β_t] = [α_{t-1}, β_{t-1}] + w_t   (w ~ N(0, Q))

  α = intercept (also time-varying), β = hedge ratio
  Q = process noise covariance (how fast β is allowed to drift)
  R = observation noise variance

The filter outputs:
  - β_t: time-varying hedge ratio (use for position sizing)
  - α_t: time-varying intercept
  - spread_t: y_t - β_t * x_t - α_t (stationary if cointegrated)
  - P_t: state covariance (uncertainty in β estimate)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class KalmanState:
    beta: np.ndarray       # hedge ratios over time
    alpha: np.ndarray      # intercepts over time
    spread: np.ndarray     # filtered spread
    variance: np.ndarray   # state variance (uncertainty)
    dates: pd.DatetimeIndex


def kalman_filter(
    price_a: pd.Series,
    price_b: pd.Series,
    delta: float = 1e-4,      # process noise — controls how fast β can drift
                               # higher δ → β changes faster (more adaptive)
                               # lower δ → β more stable (slower to adapt)
    R: float = None,           # observation noise — if None, estimated from data
) -> KalmanState:
    """
    Two-state Kalman filter: simultaneously estimates α and β.

    delta is the key tuning parameter:
      delta=1e-5: very stable hedge ratio (almost static)
      delta=1e-4: moderate adaptation (recommended for daily pairs)
      delta=1e-3: fast adaptation (tracks regime changes quickly)
    """
    # Align series
    idx = price_a.index.intersection(price_b.index)
    y = np.log(price_a.loc[idx].values)   # log prices
    x = np.log(price_b.loc[idx].values)
    n = len(y)

    # Process noise covariance (2x2 for [α, β])
    Q = delta / (1 - delta) * np.eye(2)

    # Observation noise (scalar) — initialized from first 30-day OLS residuals
    if R is None:
        X30 = np.column_stack([np.ones(30), x[:30]])
        params = np.linalg.lstsq(X30, y[:30], rcond=None)[0]
        resid = y[:30] - X30 @ params
        R = float(resid.var())
        R = max(R, 1e-8)

    # State: [α, β]
    theta = np.zeros(2)       # initial state (α=0, β=0)
    P = np.eye(2) * 1.0       # initial state covariance (high uncertainty)

    alphas = np.zeros(n)
    betas = np.zeros(n)
    spreads = np.zeros(n)
    variances = np.zeros(n)

    for t in range(n):
        F = np.array([1.0, x[t]])  # observation matrix at time t

        # Predict
        # (state transition = identity: α and β drift by Q)
        theta_pred = theta
        P_pred = P + Q

        # Innovation
        y_hat = F @ theta_pred
        innovation = y[t] - y_hat

        # Kalman gain
        S = F @ P_pred @ F + R        # innovation variance
        K = P_pred @ F / S             # Kalman gain (2x1)

        # Update
        theta = theta_pred + K * innovation
        P = (np.eye(2) - np.outer(K, F)) @ P_pred

        alphas[t] = theta[0]
        betas[t] = theta[1]
        spreads[t] = innovation          # y_t - F @ theta_pred = filtered spread
        variances[t] = S

    return KalmanState(
        beta=betas,
        alpha=alphas,
        spread=spreads,
        variance=variances,
        dates=idx,
    )


def kalman_zscore(
    state: KalmanState,
    window: int = 20,
) -> pd.Series:
    """
    Rolling z-score of the Kalman spread.
    window: lookback for rolling mean/std normalization.
    """
    spread = pd.Series(state.spread, index=state.dates)
    rolling_mean = spread.rolling(window).mean()
    rolling_std = spread.rolling(window).std(ddof=1)
    zscore = (spread - rolling_mean) / rolling_std.replace(0, np.nan)
    return zscore


def compare_hedge_methods(
    price_a: pd.Series,
    price_b: pd.Series,
    rolling_window: int = 60,
) -> pd.DataFrame:
    """
    Compare Kalman vs rolling OLS hedge ratio over time.
    Useful for showing Kalman adapts smoother and without window-end artifacts.
    """
    from pairs.cointegration import rolling_hedge_ratio

    # Align
    idx = price_a.index.intersection(price_b.index)
    pa, pb = price_a.loc[idx], price_b.loc[idx]

    state = kalman_filter(pa, pb)
    kalman_beta = pd.Series(state.beta, index=state.dates)

    rolling_beta = rolling_hedge_ratio(pa, pb, window=rolling_window)

    return pd.DataFrame({
        "kalman_beta": kalman_beta,
        f"rolling_{rolling_window}d_beta": rolling_beta,
    }).dropna()
