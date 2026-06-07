"""
Z-score based signal generation for pairs trading.

Entry/exit rules:
  LONG spread  (buy A, sell B): z-score < -entry_z  → expect spread to rise
  SHORT spread (sell A, buy B): z-score > +entry_z  → expect spread to fall
  Exit long:   z-score > -exit_z  (spread reverted toward mean)
  Exit short:  z-score < +exit_z
  Stop:        z-score exceeds stop_z (spread diverging — mean reversion failed)

Position sizing: inversely proportional to spread volatility (vol-scaled entry).
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class SignalConfig:
    entry_z: float = 2.0        # enter when |z| > entry_z
    exit_z: float = 0.5         # exit when |z| < exit_z (mean reversion)
    stop_z: float = 3.5         # stop-loss when |z| > stop_z (diverging)
    zscore_window: int = 20     # rolling window for z-score normalization
    vol_scale: bool = True      # scale position size by spread vol


def compute_zscore(
    spread: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Rolling z-score with forward-bias protection (only uses past data)."""
    mu = spread.rolling(window, min_periods=window // 2).mean()
    sigma = spread.rolling(window, min_periods=window // 2).std(ddof=1)
    return (spread - mu) / sigma.replace(0, np.nan)


def generate_signals(
    zscore: pd.Series,
    cfg: SignalConfig = None,
) -> pd.Series:
    """
    Generate position signals from z-score series.
    Returns: +1 (long spread), -1 (short spread), 0 (flat)
    Applied with 1-day delay (signal generated at close, enter next open).
    """
    if cfg is None:
        cfg = SignalConfig()

    signals = pd.Series(0, index=zscore.index, dtype=float)
    position = 0

    for i in range(1, len(zscore)):
        z = zscore.iloc[i - 1]  # use previous bar's z to avoid lookahead

        if np.isnan(z):
            signals.iloc[i] = 0
            position = 0
            continue

        if position == 0:
            if z < -cfg.entry_z:
                position = 1   # long spread
            elif z > cfg.entry_z:
                position = -1  # short spread

        elif position == 1:
            if z > -cfg.exit_z:
                position = 0   # exit long
            elif z < -cfg.stop_z:
                position = 0   # stop loss

        elif position == -1:
            if z < cfg.exit_z:
                position = 0   # exit short
            elif z > cfg.stop_z:
                position = 0   # stop loss

        signals.iloc[i] = position

    return signals


def vol_scalar(spread: pd.Series, window: int = 20, target_vol: float = 0.01) -> pd.Series:
    """
    Inverse-vol scalar for spread position sizing.
    Scales position size so each trade targets ~constant spread vol.
    """
    ewm_vol = spread.ewm(span=window, adjust=False).std()
    scalar = target_vol / ewm_vol.replace(0, np.nan)
    return scalar.clip(0.25, 4.0).fillna(1.0)
