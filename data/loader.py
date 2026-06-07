"""
Data loader: fetch daily adjusted close prices via yfinance, cache as parquet.
"""

import os
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).parent.parent / "output" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_prices(
    tickers: list[str],
    start: str = "2015-01-01",
    end: str = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download adjusted close prices for a list of tickers.
    Caches result as parquet to avoid repeat API calls.
    Returns DataFrame with tickers as columns, dates as index.
    """
    key = "_".join(sorted(tickers)) + f"_{start}_{end or 'latest'}"
    cache_path = CACHE_DIR / f"{key}.parquet"

    if cache_path.exists() and not force_refresh:
        df = pd.read_parquet(cache_path)
        print(f"  [cache] Loaded {len(tickers)} tickers ({len(df)} days)")
        return df

    print(f"  [fetch] Downloading {len(tickers)} tickers from yfinance …")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        df = raw["Close"]
    else:
        df = raw[["Close"]].rename(columns={"Close": tickers[0]})

    df = df.dropna(how="all").ffill().bfill()
    df.to_parquet(cache_path)
    print(f"  [fetch] Done: {df.shape[0]} days, {df.shape[1]} tickers")
    return df


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    import numpy as np
    return np.log(prices / prices.shift(1)).dropna()


# Curated universe of cointegration-candidate pairs
# Grouped by sector for economic rationale
UNIVERSE = {
    "energy":    ["XOM", "CVX", "COP", "EOG", "SLB"],
    "banks":     ["JPM", "BAC", "WFC", "C", "GS"],
    "tech":      ["MSFT", "GOOGL", "META", "AMZN"],
    "retail":    ["WMT", "TGT", "COST", "KR"],
    "beverages": ["KO", "PEP"],
    "indices":   ["SPY", "QQQ", "IWM", "DIA"],
    "metals":    ["GLD", "SLV", "GDX", "GDXJ"],
    "airlines":  ["DAL", "UAL", "AAL", "LUV"],
    "pharma":    ["JNJ", "PFE", "MRK", "ABT"],
    "utilities": ["NEE", "DUK", "SO", "AEP"],
}


def all_pairs_in_sector(sector: str) -> list[tuple[str, str]]:
    tickers = UNIVERSE.get(sector, [])
    return [(tickers[i], tickers[j])
            for i in range(len(tickers))
            for j in range(i + 1, len(tickers))]


def all_pairs(sectors: list[str] = None) -> list[tuple[str, str]]:
    sectors = sectors or list(UNIVERSE.keys())
    pairs = []
    for s in sectors:
        pairs.extend(all_pairs_in_sector(s))
    return pairs
