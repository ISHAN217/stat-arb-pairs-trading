"""
Cointegration tests: Engle-Granger and Johansen.
Also computes half-life of mean reversion (Ornstein-Uhlenbeck).

Key concepts:
  - Engle-Granger: tests if OLS residuals of Y ~ β*X are stationary (ADF)
  - Johansen: tests rank of cointegration via trace/max-eigenvalue statistics
  - Half-life: how fast the spread reverts to mean (from OU process fit)
    half_life = -ln(2) / ln(β_ou) where β_ou from Δspread ~ β*spread_{t-1}
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from dataclasses import dataclass
from typing import Optional


@dataclass
class CointResult:
    ticker_a: str
    ticker_b: str
    eg_pvalue: float          # Engle-Granger p-value (lower = more cointegrated)
    eg_stat: float
    johansen_trace_stat: float
    johansen_crit_95: float
    johansen_cointegrated: bool
    hedge_ratio: float         # OLS hedge ratio β (buy A, short β * B)
    half_life_days: float      # OU half-life
    spread_adf_pvalue: float   # ADF on residuals
    spread_mean: float
    spread_std: float
    hurst_exponent: float      # < 0.5 = mean-reverting


def engle_granger(
    price_a: pd.Series,
    price_b: pd.Series,
    ticker_a: str = "A",
    ticker_b: str = "B",
) -> CointResult:
    """
    Full cointegration analysis for a pair.
    Regresses log(A) on log(B), tests residuals for stationarity.
    """
    log_a = np.log(price_a.dropna())
    log_b = np.log(price_b.dropna())

    # Align
    idx = log_a.index.intersection(log_b.index)
    log_a, log_b = log_a.loc[idx], log_b.loc[idx]

    # OLS hedge ratio: log_a = α + β * log_b + ε
    X = add_constant(log_b.values)
    model = OLS(log_a.values, X).fit()
    hedge_ratio = model.params[1]
    spread = log_a.values - hedge_ratio * log_b.values

    # Engle-Granger (statsmodels coint = runs ADF on OLS residuals)
    eg_stat, eg_pvalue, _ = coint(log_a.values, log_b.values)

    # ADF on spread directly
    adf_result = adfuller(spread, maxlag=1, autolag=None)
    spread_adf_pvalue = adf_result[1]

    # Johansen test
    combined = np.column_stack([log_a.values, log_b.values])
    joh = coint_johansen(combined, det_order=0, k_ar_diff=1)
    trace_stat = joh.lr1[0]          # trace statistic for r=0
    crit_95 = joh.cvt[0, 1]          # 95% critical value
    johansen_cointegrated = trace_stat > crit_95

    # Half-life (OU process)
    spread_series = pd.Series(spread)
    half_life = compute_half_life(spread_series)

    # Hurst exponent
    hurst = hurst_exponent(spread_series)

    return CointResult(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        eg_pvalue=round(eg_pvalue, 6),
        eg_stat=round(eg_stat, 4),
        johansen_trace_stat=round(trace_stat, 4),
        johansen_crit_95=round(crit_95, 4),
        johansen_cointegrated=johansen_cointegrated,
        hedge_ratio=round(hedge_ratio, 6),
        half_life_days=round(half_life, 2),
        spread_adf_pvalue=round(spread_adf_pvalue, 6),
        spread_mean=round(spread.mean(), 6),
        spread_std=round(spread.std(ddof=1), 6),
        hurst_exponent=round(hurst, 4),
    )


def compute_half_life(spread: pd.Series) -> float:
    """
    Fit OU process: Δspread_t = α + β * spread_{t-1} + ε
    Half-life = -ln(2) / ln(1 + β)
    """
    spread = spread.dropna()
    lag = spread.shift(1).dropna()
    delta = spread.diff().dropna()
    lag, delta = lag.align(delta, join="inner")

    X = add_constant(lag.values)
    model = OLS(delta.values, X).fit()
    beta = model.params[1]

    if beta >= 0:
        return np.inf   # non-mean-reverting
    half_life = -np.log(2) / np.log(1 + beta)
    return max(0.0, half_life)


def hurst_exponent(series: pd.Series) -> float:
    """
    Hurst exponent via variance-of-increments method.
    Var(X_{t+τ} - X_t) ~ τ^{2H}  →  slope of log-log plot = 2H

    H < 0.5 → mean-reverting
    H = 0.5 → random walk
    H > 0.5 → trending
    """
    x = series.dropna().values
    n = len(x)
    if n < 50:
        return 0.5

    lags = np.unique(np.logspace(0, np.log10(n // 4), 20).astype(int))
    lags = lags[lags >= 1]

    log_lags, log_vars = [], []
    for lag in lags:
        diffs = x[lag:] - x[:-lag]
        var = np.var(diffs, ddof=1)
        if var > 0:
            log_lags.append(np.log(lag))
            log_vars.append(np.log(var))

    if len(log_lags) < 3:
        return 0.5

    slope = np.polyfit(log_lags, log_vars, 1)[0]
    hurst = slope / 2.0
    return float(np.clip(hurst, 0.0, 1.0))


def rolling_hedge_ratio(
    price_a: pd.Series,
    price_b: pd.Series,
    window: int = 60,
) -> pd.Series:
    """
    Rolling OLS hedge ratio — simpler alternative to Kalman for comparison.
    """
    log_a = np.log(price_a)
    log_b = np.log(price_b)
    ratios = []
    for i in range(window, len(log_a) + 1):
        ya = log_a.iloc[i - window:i].values
        xb = log_b.iloc[i - window:i].values
        X = add_constant(xb)
        beta = OLS(ya, X).fit().params[1]
        ratios.append(beta)
    idx = log_a.index[window - 1:]
    return pd.Series(ratios, index=idx)
