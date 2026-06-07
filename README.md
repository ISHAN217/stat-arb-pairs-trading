# Statistical Arbitrage — Pairs Trading System

End-to-end pairs trading research framework: cointegration testing, Kalman filter hedge ratios, walk-forward IS/OOS backtesting, and portfolio construction. Built from scratch — no Zipline or QuantConnect dependency.

## Architecture

| Module | Description |
|---|---|
| `data/loader.py` | yfinance data fetch with local parquet cache, curated sector universe |
| `pairs/cointegration.py` | Engle-Granger + Johansen tests, OU half-life, Hurst exponent (DFA method) |
| `pairs/screener.py` | Universe screener with composite ranking score |
| `signals/kalman.py` | Two-state Kalman filter for dynamic hedge ratio (δ-tunable) |
| `signals/zscore.py` | Z-score signal generation with entry/exit/stop thresholds |
| `backtest/engine.py` | Walk-forward IS/OOS backtester with transaction costs and vol-scaling |
| `analysis/report.py` | Full tearsheet runner |

## Key Design Decisions

**Kalman filter over rolling OLS**: The Kalman filter treats the hedge ratio as a latent state evolving over time, updating optimally given observation noise. Rolling OLS requires an arbitrary window choice and weights all observations equally — suboptimal when the relationship drifts. The `δ` parameter (process noise) controls adaptation speed: `δ=1e-5` (near-static) to `δ=1e-3` (fast-adapting).

**Engle-Granger + Johansen dual confirmation**: EG tests residual stationarity from a single OLS regression (direction-dependent). Johansen tests the cointegration rank of the system jointly (direction-independent). Pairs confirmed by both are stronger candidates.

**Hurst exponent via variance-of-increments**: More reliable than R/S analysis for financial time series. `Var(X_{t+τ} − X_t) ~ τ^{2H}` — slope of log-log plot gives 2H. H < 0.5 indicates mean reversion; H > 0.5 indicates trending.

**Vol-scaled position sizing**: Entry notional scales inversely with spread EWMA volatility (`target_vol / ewm_vol`), keeping each trade's expected dollar risk roughly constant across pairs and market regimes.

## Results (IS: 2015–2020, OOS: 2021–2026)

### IS Screening — Top Pairs

| Pair | EG p-val | Half-Life | Hurst | Johansen | Score |
|---|---|---|---|---|---|
| EOG/WFC | 0.031 | 42d | 0.376 | ✅ | 30.2 |
| KO/PEP | 0.080 | 43d | 0.382 | ❌ | 4.7 |
| QQQ/SLB | 0.075 | 77d | 0.394 | ❌ | 4.3 |

### OOS Performance — All Pairs

| Pair | OOS Sharpe | Hit Rate | Trades |
|---|---|---|---|
| EOG/WFC | -0.006 | 38.6% | 57 |
| QQQ/SLB | -0.230 | 50.0% | 54 |
| KO/PEP | -1.647 | 34.4% | 64 |

### What This Shows

**All pairs deteriorated in OOS (2021–2026).** This is the most important finding:

1. **Regime breaks matter more than statistical tests.** KO/PEP appeared cointegrated in IS (p=0.08) but the pair broke during the 2022 inflation shock — Pepsi and Coke had dramatically different pricing power and cost structures in high-inflation environments. Statistical cointegration tests are backward-looking by design.

2. **Energy sector pairs (SLB-based) broke hardest.** SLB (oil services) diverged from consumer and index pairs during the energy transition and the 2022 commodity supercycle — regime breaks that no statistical test could have flagged in advance.

3. **EOG/WFC was the most robust** (OOS Sharpe ≈ 0) — it didn't make money, but it didn't blow up either. It was also the only Johansen-confirmed pair, suggesting the dual-confirmation filter adds regime robustness.

4. **Half-life predicts mean reversion speed, not regime survival.** A 42-day half-life is only meaningful if the cointegrating relationship is stable — it tells you how fast the spread reverts within regime, not whether the regime will persist.

### Implications for Live Trading

Pairs trading requires:
- **Continuous re-screening**: re-run cointegration tests quarterly; retire pairs whose p-value exceeds threshold
- **Regime detection overlay**: reduce position sizes or halt trading when broad correlation regimes shift (e.g., 2022 correlated selloff)
- **Tight stop-losses**: the `stop_z=3.5` parameter is critical — unlimited loss on a diverging spread is the primary risk

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m analysis.report
```

**Test a specific pair:**
```python
from data.loader import fetch_prices
from pairs.cointegration import engle_granger
from signals.kalman import kalman_filter, kalman_zscore
from backtest.engine import run_backtest, BacktestConfig

prices = fetch_prices(["KO", "PEP"])
result = engle_granger(prices["KO"], prices["PEP"], "KO", "PEP")
print(f"EG p-value: {result.eg_pvalue:.4f}")
print(f"Half-life:  {result.half_life_days:.1f} days")
print(f"Johansen:   {result.johansen_cointegrated}")

backtest = run_backtest(prices["KO"], prices["PEP"], "KO", "PEP", BacktestConfig())
print(backtest["metrics"])
```

**Screen a universe:**
```python
from data.loader import fetch_prices, UNIVERSE
from pairs.screener import screen_pairs, print_top_pairs

tickers = UNIVERSE["energy"] + UNIVERSE["banks"]
prices = fetch_prices(tickers)
df = screen_pairs(prices, is_end="2020-12-31")
print_top_pairs(df)
```
