"""
Pair screener: tests all pairs in a universe for cointegration,
ranks by composite score, returns top candidates.

Composite score rewards:
  - Low EG p-value (strong cointegration signal)
  - Johansen confirmation
  - Short half-life (fast mean reversion)
  - Low Hurst exponent (mean-reverting spread)
  - Reasonable half-life range (5-60 days — too short = noise, too long = slow)
"""

import numpy as np
import pandas as pd
from itertools import combinations

from pairs.cointegration import engle_granger, CointResult


def screen_pairs(
    prices: pd.DataFrame,
    is_end: str = None,          # use only IS data for screening
    eg_pvalue_threshold: float = 0.05,
    half_life_min: int = 5,
    half_life_max: int = 60,
    require_johansen: bool = False,
    min_hurst_advantage: float = 0.0,  # hurst must be < 0.5 - this
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Screen all pairs in the price DataFrame for cointegration.
    Returns sorted DataFrame of results.
    """
    if is_end:
        prices = prices[prices.index <= is_end]

    tickers = prices.columns.tolist()
    pairs = list(combinations(tickers, 2))

    if verbose:
        print(f"  Screening {len(pairs)} pairs across {len(tickers)} tickers …")

    results = []
    for i, (a, b) in enumerate(pairs):
        if verbose and i % 20 == 0 and i > 0:
            print(f"    {i}/{len(pairs)} …")

        pa = prices[a].dropna()
        pb = prices[b].dropna()
        common = pa.index.intersection(pb.index)
        if len(common) < 252:  # need at least 1 year of data
            continue

        try:
            result = engle_granger(pa.loc[common], pb.loc[common], a, b)
            results.append(result)
        except Exception as e:
            if verbose:
                print(f"    Warning: {a}/{b} failed — {e}")
            continue

    df = _results_to_df(results)
    if df.empty:
        if verbose:
            print("  No pairs passed cointegration tests.")
        return df
    df = _apply_filters(df, eg_pvalue_threshold, half_life_min, half_life_max,
                        require_johansen, min_hurst_advantage)
    df = _score_and_rank(df)

    if verbose:
        print(f"  → {len(df)} pairs passed filters (from {len(results)} tested)")

    return df


def _results_to_df(results: list[CointResult]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in results])


def _apply_filters(
    df: pd.DataFrame,
    eg_pvalue_threshold: float,
    half_life_min: int,
    half_life_max: int,
    require_johansen: bool,
    min_hurst_advantage: float,
) -> pd.DataFrame:
    mask = (
        (df["eg_pvalue"] < eg_pvalue_threshold) &
        (df["half_life_days"] >= half_life_min) &
        (df["half_life_days"] <= half_life_max) &
        (df["half_life_days"] < np.inf)
    )
    if min_hurst_advantage > 0:
        mask &= df["hurst_exponent"] < 0.5 - min_hurst_advantage
    if require_johansen:
        mask &= df["johansen_cointegrated"]
    return df[mask].copy()


def _score_and_rank(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite score (0-100):
      40% — EG p-value (lower = better, capped at 0.05)
      30% — Half-life proximity to 20 days (optimal for daily trading)
      20% — Hurst exponent distance from 0.5
      10% — Johansen confirmation bonus
    """
    if df.empty:
        return df

    # EG p-value score (lower is better)
    df["score_pvalue"] = (1 - df["eg_pvalue"] / 0.05).clip(0, 1) * 40

    # Half-life score: peaks at 20 days, drops off on both sides
    optimal_hl = 20
    df["score_halflife"] = (1 - abs(df["half_life_days"] - optimal_hl) / optimal_hl).clip(0, 1) * 30

    # Hurst score: lower is better (more mean-reverting)
    df["score_hurst"] = (0.5 - df["hurst_exponent"]).clip(0, 0.5) / 0.5 * 20

    # Johansen bonus
    df["score_johansen"] = df["johansen_cointegrated"].astype(float) * 10

    df["composite_score"] = (
        df["score_pvalue"] + df["score_halflife"] +
        df["score_hurst"] + df["score_johansen"]
    ).round(2)

    return df.sort_values("composite_score", ascending=False).reset_index(drop=True)


def print_top_pairs(df: pd.DataFrame, n: int = 10):
    print(f"\n  {'Rank':<5} {'Pair':<14} {'EG p-val':>9} {'HL(d)':>7} {'Hurst':>7} "
          f"{'Hedge β':>9} {'Johansen':>9} {'Score':>7}")
    print(f"  {'─' * 72}")
    for i, row in df.head(n).iterrows():
        joh = "✅" if row["johansen_cointegrated"] else "  "
        print(f"  {i+1:<5} {row['ticker_a']}/{row['ticker_b']:<10} "
              f"{row['eg_pvalue']:>9.4f} {row['half_life_days']:>7.1f} "
              f"{row['hurst_exponent']:>7.4f} {row['hedge_ratio']:>9.4f} "
              f"{joh:>9} {row['composite_score']:>7.1f}")
