# Jordy_Visser_Indicators

An interactive **Python** and **Streamlit** dashboard for tracking macro regimes, credit/labor risk checkpoints, multi-timeframe RSI momentum and breadth, sector ETF trends, and options spread/volatility signals.

## Key Modules & Indicators
- **Macro Regime & Risk Gates:** DXY 20d MA, Copper/Gold ratio, S&P 500 252d YoY returns, BAA–10Y credit spread (`CP1`), and weekly initial jobless claims (`CP2`).
- **Multi-Horizon RSI & Breadth:** 14d, 20d, 50d, and 200d RSI across index benchmarks, S&P 500 constituents, and top-10 ETF holdings.
- **Sector & Options Diagnostics:** Sector ETF trend/stance overlays, sector RSI options chains, and SPY ATM bid-ask spread, IV vs. 20d HV, expected move, and put/call OI/skew metrics.
- **Workflow & Logging:** Regime scoring, signal generation, and CSV logging for daily state and positions.
