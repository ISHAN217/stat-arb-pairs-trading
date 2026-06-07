"""
Walk-forward IS/OOS backtester for pairs trading strategies.

Architecture:
  - IS period: fit cointegration, calibrate z-score thresholds
  - OOS period: trade on signals, never re-fit parameters
  - P&L: dollar-neutral: long $1 of A, short $hedge_ratio of B
  - Costs: commission + bid-ask spread (configurable)
  - Metrics: Sharpe, Sortino, Calmar, MaxDD, hit rate, avg holding period
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from signals.kalman import kalman_filter, kalman_zscore
from signals.zscore import SignalConfig, generate_signals, compute_zscore, vol_scalar
from pairs.cointegration import engle_granger


@dataclass
class BacktestConfig:
    is_end: str = "2020-12-31"             # IS/OOS split date
    notional: float = 100_000              # dollar notional per leg
    commission_bps: float = 5.0            # one-way transaction cost (bps)
    slippage_bps: float = 3.0             # one-way slippage estimate
    use_kalman: bool = True                # True = Kalman, False = rolling OLS spread
    signal: SignalConfig = field(default_factory=SignalConfig)
    use_vol_scaling: bool = True           # scale position by spread vol


@dataclass
class TradeRecord:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    direction: str          # "LONG_SPREAD" or "SHORT_SPREAD"
    entry_z: float
    exit_z: float
    pnl_dollar: float
    holding_days: int
    exit_reason: str        # "MEAN_REVERT", "STOP", "EOD"


def run_backtest(
    price_a: pd.Series,
    price_b: pd.Series,
    ticker_a: str,
    ticker_b: str,
    cfg: BacktestConfig = None,
) -> dict:
    """
    Full walk-forward backtest for a single pair.

    Returns dict with:
      - trades: list of TradeRecord
      - daily_pnl: pd.Series (daily P&L in dollars)
      - metrics: performance summary dict
      - spread: full spread series
      - zscore: full z-score series
    """
    if cfg is None:
        cfg = BacktestConfig()

    sig_cfg = cfg.signal
    cost_bps = (cfg.commission_bps + cfg.slippage_bps) / 10_000

    # Align
    idx = price_a.index.intersection(price_b.index)
    pa = price_a.loc[idx]
    pb = price_b.loc[idx]

    # ── IS: fit cointegration ─────────────────────────────────────────────────
    is_mask = pa.index <= cfg.is_end
    pa_is, pb_is = pa[is_mask], pb[is_mask]

    if cfg.use_kalman:
        # Fit Kalman on IS only, then run forward on full series
        state_full = kalman_filter(pa, pb)
        spread_full = pd.Series(state_full.spread, index=state_full.dates)
        zscore_full = kalman_zscore(state_full, window=sig_cfg.zscore_window)
    else:
        # Static OLS hedge ratio (IS only), apply to full series
        coint_result = engle_granger(pa_is, pb_is, ticker_a, ticker_b)
        beta = coint_result.hedge_ratio
        spread_full = np.log(pa) - beta * np.log(pb)
        zscore_full = compute_zscore(spread_full, window=sig_cfg.zscore_window)

    # ── Vol scalar for position sizing ────────────────────────────────────────
    v_scalar = vol_scalar(spread_full, window=sig_cfg.zscore_window) if cfg.use_vol_scaling \
               else pd.Series(1.0, index=spread_full.index)

    # ── Generate signals ──────────────────────────────────────────────────────
    signals = generate_signals(zscore_full, sig_cfg)

    # ── OOS simulation ────────────────────────────────────────────────────────
    oos_mask = pa.index > cfg.is_end
    pa_oos = pa[oos_mask]
    pb_oos = pb[oos_mask]
    sig_oos = signals[oos_mask]
    z_oos = zscore_full[oos_mask]
    vs_oos = v_scalar[oos_mask]

    trades = []
    daily_pnl = pd.Series(0.0, index=pa_oos.index)

    position = 0
    entry_date = None
    entry_pa = entry_pb = 0.0
    entry_z = 0.0

    for i in range(1, len(pa_oos)):
        date = pa_oos.index[i]
        prev_date = pa_oos.index[i - 1]
        new_sig = sig_oos.iloc[i]
        cur_z = z_oos.iloc[i]
        size = vs_oos.iloc[i]
        notional = cfg.notional * size

        # Compute daily P&L if in position
        if position != 0:
            ret_a = pa_oos.iloc[i] / pa_oos.iloc[i - 1] - 1
            ret_b = pb_oos.iloc[i] / pb_oos.iloc[i - 1] - 1

            if position == 1:   # long A, short B
                step_pnl = notional * (ret_a - ret_b)
            else:               # short A, long B
                step_pnl = notional * (ret_b - ret_a)

            daily_pnl.iloc[i] += step_pnl

        # Handle exits
        if position != 0 and new_sig != position:
            # Closing trade
            cost = notional * cost_bps * 2  # round-trip on two legs
            daily_pnl.iloc[i] -= cost

            if new_sig == 0:
                reason = "MEAN_REVERT" if abs(cur_z) < sig_cfg.stop_z else "STOP"
            else:
                reason = "REVERSE"

            trade_pnl = daily_pnl.loc[entry_date:date].sum()
            trades.append(TradeRecord(
                entry_date=entry_date,
                exit_date=date,
                direction="LONG_SPREAD" if position == 1 else "SHORT_SPREAD",
                entry_z=round(entry_z, 3),
                exit_z=round(cur_z, 3) if not np.isnan(cur_z) else 0.0,
                pnl_dollar=round(trade_pnl, 2),
                holding_days=(date - entry_date).days,
                exit_reason=reason,
            ))
            position = 0

        # Handle entries
        if position == 0 and new_sig != 0:
            position = int(new_sig)
            entry_date = date
            entry_pa = pa_oos.iloc[i]
            entry_pb = pb_oos.iloc[i]
            entry_z = cur_z if not np.isnan(cur_z) else 0.0
            # Entry cost
            cost = notional * cost_bps * 2
            daily_pnl.iloc[i] -= cost

    # Close any open position at end
    if position != 0 and entry_date is not None:
        trade_pnl = daily_pnl.loc[entry_date:].sum()
        trades.append(TradeRecord(
            entry_date=entry_date,
            exit_date=pa_oos.index[-1],
            direction="LONG_SPREAD" if position == 1 else "SHORT_SPREAD",
            entry_z=round(entry_z, 3),
            exit_z=0.0,
            pnl_dollar=round(trade_pnl, 2),
            holding_days=(pa_oos.index[-1] - entry_date).days,
            exit_reason="EOD",
        ))

    metrics = compute_metrics(daily_pnl, trades, ticker_a, ticker_b)

    return {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "trades": trades,
        "daily_pnl": daily_pnl,
        "metrics": metrics,
        "spread": spread_full,
        "zscore": zscore_full,
        "signals": signals,
    }


def compute_metrics(
    daily_pnl: pd.Series,
    trades: list[TradeRecord],
    ticker_a: str,
    ticker_b: str,
) -> dict:
    if len(daily_pnl) < 2 or daily_pnl.std() == 0:
        return {"sharpe": 0, "n_trades": 0}

    n_trades = len(trades)
    if n_trades == 0:
        return {"sharpe": 0, "n_trades": 0}

    sharpe = daily_pnl.mean() / daily_pnl.std(ddof=1) * np.sqrt(252)

    downside = daily_pnl[daily_pnl < 0]
    sortino = daily_pnl.mean() / downside.std(ddof=1) * np.sqrt(252) \
              if len(downside) > 1 else np.inf

    cum = daily_pnl.cumsum()
    dd = cum - cum.cummax()
    max_dd = dd.min()
    calmar = daily_pnl.mean() * 252 / abs(max_dd) if max_dd != 0 else np.inf

    wins = [t for t in trades if t.pnl_dollar > 0]
    losses = [t for t in trades if t.pnl_dollar <= 0]
    hit_rate = len(wins) / n_trades
    avg_win = np.mean([t.pnl_dollar for t in wins]) if wins else 0
    avg_loss = abs(np.mean([t.pnl_dollar for t in losses])) if losses else 0
    pf = avg_win / avg_loss if avg_loss > 0 else np.inf
    avg_hold = np.mean([t.holding_days for t in trades])

    long_trades = [t for t in trades if t.direction == "LONG_SPREAD"]
    short_trades = [t for t in trades if t.direction == "SHORT_SPREAD"]

    return {
        "pair": f"{ticker_a}/{ticker_b}",
        "n_trades": n_trades,
        "n_long": len(long_trades),
        "n_short": len(short_trades),
        "hit_rate": round(hit_rate, 3),
        "profit_factor": round(pf, 3) if pf != np.inf else 999,
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_drawdown": round(max_dd, 2),
        "total_pnl": round(daily_pnl.sum(), 2),
        "ann_pnl": round(daily_pnl.mean() * 252, 2),
        "avg_hold_days": round(avg_hold, 1),
        "pct_time_in_market": round((daily_pnl != 0).mean() * 100, 1),
    }


def multi_pair_backtest(
    prices: pd.DataFrame,
    pairs: list[tuple[str, str]],
    cfg: BacktestConfig = None,
    verbose: bool = True,
) -> list[dict]:
    """Run backtest on multiple pairs, return sorted by OOS Sharpe."""
    results = []
    for a, b in pairs:
        if a not in prices.columns or b not in prices.columns:
            continue
        try:
            r = run_backtest(prices[a], prices[b], a, b, cfg)
            results.append(r)
            if verbose:
                m = r["metrics"]
                print(f"  {a}/{b:<10} Sharpe={m.get('sharpe', 0):>6.3f}  "
                      f"HitRate={m.get('hit_rate', 0):.1%}  "
                      f"Trades={m.get('n_trades', 0):>3}  "
                      f"PnL=${m.get('total_pnl', 0):>+8,.0f}")
        except Exception as e:
            if verbose:
                print(f"  {a}/{b}: ERROR — {e}")
    return sorted(results, key=lambda x: x["metrics"].get("sharpe", 0), reverse=True)
