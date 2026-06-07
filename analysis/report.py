"""
Full tearsheet and diagnostic plots for pairs trading results.
Run as: python -m analysis.report
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.loader import fetch_prices, UNIVERSE, all_pairs
from pairs.screener import screen_pairs, print_top_pairs
from pairs.cointegration import engle_granger
from signals.kalman import kalman_filter, kalman_zscore, compare_hedge_methods
from backtest.engine import run_backtest, multi_pair_backtest, BacktestConfig
from signals.zscore import SignalConfig


IS_END = "2020-12-31"
OOS_START = "2021-01-01"


def plot_pair_tearsheet(result: dict, save_path: str = None):
    """6-panel tearsheet for a single pair."""
    ta, tb = result["ticker_a"], result["ticker_b"]
    daily_pnl = result["daily_pnl"]
    spread = result["spread"]
    zscore = result["zscore"]
    signals = result["signals"]
    trades = result["trades"]
    m = result["metrics"]

    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

    # 1. Spread & z-score
    ax1 = fig.add_subplot(gs[0, :])
    ax1_r = ax1.twinx()
    spread_oos = spread[spread.index > IS_END]
    z_oos = zscore[zscore.index > IS_END]
    sig_oos = signals[signals.index > IS_END]

    ax1.plot(spread_oos.index, spread_oos.values, color="steelblue", linewidth=0.8,
             alpha=0.6, label="Spread (log)")
    ax1_r.plot(z_oos.index, z_oos.values, color="orange", linewidth=1.0, label="Z-score")
    ax1_r.axhline(2.0, color="tomato", linestyle="--", alpha=0.6, linewidth=0.8)
    ax1_r.axhline(-2.0, color="seagreen", linestyle="--", alpha=0.6, linewidth=0.8)
    ax1_r.axhline(0, color="gray", linestyle=":", alpha=0.4)

    # Mark entries/exits
    for t in trades:
        color = "seagreen" if t.direction == "LONG_SPREAD" else "tomato"
        ax1_r.axvline(t.entry_date, color=color, alpha=0.3, linewidth=0.8)
        ax1_r.axvline(t.exit_date, color="gray", alpha=0.2, linewidth=0.5)

    ax1.set_title(f"{ta}/{tb} — OOS Spread & Z-Score", fontweight="bold")
    ax1.set_ylabel("Log Spread", color="steelblue")
    ax1_r.set_ylabel("Z-Score", color="orange")
    ax1_r.set_ylim(-5, 5)
    ax1.grid(alpha=0.3)

    # 2. Equity curve
    ax2 = fig.add_subplot(gs[1, 0])
    daily_pnl.cumsum().plot(ax=ax2, color="steelblue", linewidth=1.5)
    ax2.fill_between(daily_pnl.index, daily_pnl.cumsum(), 0,
                     where=daily_pnl.cumsum() > 0, alpha=0.2, color="seagreen")
    ax2.fill_between(daily_pnl.index, daily_pnl.cumsum(), 0,
                     where=daily_pnl.cumsum() < 0, alpha=0.2, color="tomato")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("OOS Cumulative P&L ($)", fontweight="bold")
    ax2.set_ylabel("P&L ($)")
    ax2.grid(alpha=0.3)

    # Stats box
    stats = (f"Sharpe: {m['sharpe']:.2f}\n"
             f"Sortino: {m['sortino']:.2f}\n"
             f"Hit Rate: {m['hit_rate']:.1%}\n"
             f"Trades: {m['n_trades']}\n"
             f"Avg Hold: {m['avg_hold_days']:.0f}d\n"
             f"Total P&L: ${m['total_pnl']:+,.0f}")
    ax2.text(0.02, 0.97, stats, transform=ax2.transAxes, va="top",
             fontsize=8, fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.85))

    # 3. Drawdown
    ax3 = fig.add_subplot(gs[1, 1])
    cum = daily_pnl.cumsum()
    dd = cum - cum.cummax()
    dd.plot(ax=ax3, color="tomato", linewidth=1.0)
    ax3.fill_between(dd.index, dd.values, 0, alpha=0.3, color="tomato")
    ax3.set_title("OOS Drawdown ($)", fontweight="bold")
    ax3.set_ylabel("Drawdown ($)")
    ax3.grid(alpha=0.3)

    # 4. Trade P&L distribution
    ax4 = fig.add_subplot(gs[2, 0])
    trade_pnls = [t.pnl_dollar for t in trades]
    if trade_pnls:
        ax4.hist(trade_pnls, bins=25, color="steelblue", alpha=0.7, edgecolor="white")
        ax4.axvline(0, color="black", linestyle=":", alpha=0.6)
        ax4.axvline(np.mean(trade_pnls), color="seagreen", linestyle="--",
                    label=f"Mean: ${np.mean(trade_pnls):+,.0f}")
        ax4.set_title("Trade P&L Distribution ($)", fontweight="bold")
        ax4.set_xlabel("P&L per Trade ($)")
        ax4.legend(fontsize=8)
        ax4.grid(alpha=0.3)

    # 5. Holding period distribution
    ax5 = fig.add_subplot(gs[2, 1])
    hold_days = [t.holding_days for t in trades]
    if hold_days:
        ax5.hist(hold_days, bins=20, color="purple", alpha=0.7, edgecolor="white")
        ax5.axvline(np.mean(hold_days), color="orange", linestyle="--",
                    label=f"Mean: {np.mean(hold_days):.0f}d")
        ax5.set_title("Holding Period Distribution (days)", fontweight="bold")
        ax5.set_xlabel("Days Held")
        ax5.legend(fontsize=8)
        ax5.grid(alpha=0.3)

    fig.suptitle(
        f"Pairs Trading Tearsheet: {ta} / {tb}  |  OOS: {OOS_START} → present",
        fontsize=13, fontweight="bold"
    )
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()
    return fig


def plot_kalman_vs_rolling(prices: pd.DataFrame, ticker_a: str, ticker_b: str, save_path=None):
    """Compare Kalman and rolling OLS hedge ratios."""
    from signals.kalman import compare_hedge_methods
    comp = compare_hedge_methods(prices[ticker_a], prices[ticker_b])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    comp["kalman_beta"].plot(ax=ax1, color="steelblue", linewidth=1.2, label="Kalman")
    comp.iloc[:, 1].plot(ax=ax1, color="orange", linewidth=1.0, linestyle="--",
                         label=f"Rolling {comp.columns[1]}")
    ax1.axvline(pd.Timestamp(IS_END), color="tomato", linestyle=":", alpha=0.7, label="IS/OOS")
    ax1.set_title(f"{ticker_a}/{ticker_b} — Hedge Ratio: Kalman vs Rolling OLS", fontweight="bold")
    ax1.set_ylabel("Hedge Ratio β")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Price ratio for reference
    log_ratio = np.log(prices[ticker_a] / prices[ticker_b])
    log_ratio.plot(ax=ax2, color="gray", linewidth=0.8, alpha=0.7, label="log(A/B)")
    ax2.axvline(pd.Timestamp(IS_END), color="tomato", linestyle=":", alpha=0.7)
    ax2.set_title("Log Price Ratio for Reference", fontweight="bold")
    ax2.set_ylabel("log(A/B)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def run():
    print("\n" + "=" * 65)
    print("  STATISTICAL ARBITRAGE — PAIRS TRADING SYSTEM")
    print("=" * 65)

    # ── 1. Fetch data ─────────────────────────────────────────────────────────
    print("\n[1] Fetching price data …")
    sectors = ["energy", "banks", "beverages", "indices", "metals"]
    all_tickers = list({t for s in sectors for t in UNIVERSE[s]})
    prices = fetch_prices(all_tickers, start="2015-01-01")

    # ── 2. Screen pairs on IS data only ───────────────────────────────────────
    print("\n[2] Screening pairs (IS data only, up to 2020-12-31) …")
    screen_df = screen_pairs(
        prices,
        is_end=IS_END,
        eg_pvalue_threshold=0.10,
        half_life_min=3,
        half_life_max=120,
        require_johansen=False,
        verbose=True,
    )

    print(f"\n  Top pairs by composite score:")
    print_top_pairs(screen_df, n=10)

    if screen_df.empty:
        print("  No cointegrated pairs found — try relaxing thresholds.")
        return

    # ── 3. Backtest top pairs OOS ─────────────────────────────────────────────
    top_pairs = [(row["ticker_a"], row["ticker_b"]) for _, row in screen_df.head(8).iterrows()]

    cfg = BacktestConfig(
        is_end=IS_END,
        notional=100_000,
        commission_bps=5.0,
        slippage_bps=3.0,
        use_kalman=True,
        signal=SignalConfig(entry_z=2.0, exit_z=0.5, stop_z=3.5, zscore_window=20),
        use_vol_scaling=True,
    )

    print(f"\n[3] OOS backtest on top {len(top_pairs)} pairs (Kalman + vol-scaled) …")
    print(f"  {'Pair':<14} {'Sharpe':>8} {'HitRate':>8} {'Trades':>7} {'PnL':>10}")
    print(f"  {'─' * 52}")
    results = multi_pair_backtest(prices, top_pairs, cfg, verbose=True)

    # ── 4. Portfolio combination ───────────────────────────────────────────────
    print("\n[4] Portfolio of all pairs (equal-weight, IS/OOS comparison) …")
    pos_results = results  # show all, not just positive
    if pos_results:
        port_pnl = sum(r["daily_pnl"] for r in pos_results) / len(pos_results)
        port_pnl = port_pnl.dropna()
        sharpe = port_pnl.mean() / port_pnl.std(ddof=1) * np.sqrt(252)
        cum = port_pnl.cumsum()
        dd = (cum - cum.cummax()).min()
        print(f"  Pairs in portfolio: {len(pos_results)}")
        print(f"  Portfolio Sharpe:   {sharpe:.3f}")
        print(f"  Portfolio MaxDD:    ${dd:,.0f}")
        print(f"  Total P&L:          ${port_pnl.sum():+,.0f}")

        # Correlation between pairs
        pnl_matrix = pd.concat([r["daily_pnl"].rename(r["metrics"]["pair"])
                                 for r in pos_results], axis=1).dropna()
        corr = pnl_matrix.corr()
        avg_corr = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().mean()
        print(f"  Avg pair correlation: {avg_corr:.3f}")

    # ── 5. Tearsheet for best pair ─────────────────────────────────────────────
    if results:
        best = results[0]
        ta, tb = best["ticker_a"], best["ticker_b"]
        print(f"\n[5] Generating tearsheet for best pair: {ta}/{tb} …")
        plot_pair_tearsheet(best, save_path=str(ROOT / "output" / "figures" / f"{ta}_{tb}_tearsheet.png"))
        plot_kalman_vs_rolling(prices, ta, tb,
                               save_path=str(ROOT / "output" / "figures" / f"{ta}_{tb}_kalman_vs_rolling.png"))

    print("\n  Done.")


if __name__ == "__main__":
    run()
