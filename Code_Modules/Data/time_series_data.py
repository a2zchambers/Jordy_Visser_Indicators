#!/usr/bin/env python3
"""
gate0_rsi_timeseries.py — Historical S&P 500 RSI & breadth timeseries for Gate 0.

Reuses the lookback periods, ticker source, RSI calculation, and SPY-relative
breadth thresholds from:
  - Individual_Stock_RSI_3.py (14d, period="3mo")
  - Individual_Stock_RSI_20d_3.py (20d, period="3mo")
  - Individual_Stock_RSI_50d_3.py (50d, period="6mo")
  - Individual_Stock_RSI_200d_3.py (200d, period="2y")
"""

import io
import time
import pandas as pd
import requests
import yfinance as yf

TICKERS_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)

RSI_CONFIGS = {
    14: {"period": "3mo", "col": "RSI 14d"},
    20: {"period": "3mo", "col": "RSI 20d"},
    50: {"period": "6mo", "col": "RSI 50d"},
    200: {"period": "2y", "col": "RSI 200d"},
}


def get_tickers() -> list[str]:
    r = requests.get(TICKERS_URL, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
    return list(dict.fromkeys(tickers))


def compute_rsi_series(closes: pd.Series, period: int) -> pd.Series:
    """Return full RSI time series for a close-price Series using rolling mean."""
    closes = closes.dropna()
    if len(closes) < period + 1:
        return pd.Series(dtype="float64")
    delta = closes.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.dropna()


def _extract_closes(data: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"] if "Close" in data.columns.get_level_values(0) else data
    else:
        closes = data
    if isinstance(closes, pd.Series):
        name = tickers[0] if tickers else "Close"
        closes = closes.to_frame(name=name)
    valid_cols = [c for c in tickers if c in closes.columns]
    return closes[valid_cols]


def build_gate0_rsi_timeseries(
    period: int = 200,
    batch_size: int = 50,
    delay: float = 1.5,
) -> dict:
    """
    Build historical timeseries for Gate 0 at a given RSI period (14, 20, 50, or 200).

    Returns a dict containing:
      - 'timeseries': DataFrame indexed by date with:
          ['spy_rsi', 'oversold_rel', 'below', 'in_line', 'above', 'outperforming',
           'pct_oversold_rel', 'median_rsi', 'mean_rsi', 'coverage_count']
      - 'stock_rsi_df': DataFrame of individual stock RSI series (columns = tickers)
      - 'stock_delta_df': DataFrame of (stock_rsi - spy_rsi) series (columns = tickers)
    """
    if period not in RSI_CONFIGS:
        raise ValueError(f"Unsupported RSI period {period}. Expected one of {list(RSI_CONFIGS)}.")

    lookback_period = RSI_CONFIGS[period]["period"]
    tickers = get_tickers()

    # 1. SPY reference RSI series
    spy_raw = yf.download("SPY", period=lookback_period, interval="1d", auto_adjust=True, progress=False)
    spy_closes = _extract_closes(spy_raw, ["SPY"])
    if spy_closes.empty or "SPY" not in spy_closes.columns:
        raise RuntimeError("Could not download SPY price data.")
    spy_rsi = compute_rsi_series(spy_closes["SPY"], period)
    if spy_rsi.empty:
        raise RuntimeError(f"Could not compute SPY RSI({period}) series.")

    # 2. Batch download S&P 500 constituents
    close_frames = []
    failed = list(tickers)

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        try:
            data = yf.download(
                batch,
                period=lookback_period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            batch_closes = _extract_closes(data, batch)
            if not batch_closes.empty:
                close_frames.append(batch_closes)
                for col in batch_closes.columns:
                    if not batch_closes[col].dropna().empty and col in failed:
                        failed.remove(col)
        except Exception:
            pass

        if i + batch_size < len(tickers):
            time.sleep(delay)

    # 3. Individual retry pass for remaining tickers
    retry_frames = []
    for t in failed[:]:
        try:
            data = yf.download(
                t,
                period=lookback_period,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            t_closes = _extract_closes(data, [t])
            if not t_closes.empty and t in t_closes.columns and not t_closes[t].dropna().empty:
                retry_frames.append(t_closes[[t]])
                failed.remove(t)
        except Exception:
            pass
        time.sleep(0.5)

    all_frames = close_frames + retry_frames
    if not all_frames:
        raise RuntimeError("No constituent close data retrieved.")

    closes_df = pd.concat(all_frames, axis=1)
    closes_df = closes_df.loc[:, ~closes_df.columns.duplicated()]

    # 4. Compute RSI series per constituent
    rsi_series_map = {}
    for col in closes_df.columns:
        s = compute_rsi_series(closes_df[col], period)
        if not s.empty:
            rsi_series_map[col] = s

    stock_rsi_df = pd.DataFrame(rsi_series_map).sort_index()
    common_dates = stock_rsi_df.index.intersection(spy_rsi.index)
    stock_rsi_df = stock_rsi_df.loc[common_dates]
    spy_aligned = spy_rsi.loc[common_dates]

    # 5. Relative spread vs SPY & breadth counts per date using your exact cutoffs
    delta_df = stock_rsi_df.sub(spy_aligned, axis=0)

    outperforming = (delta_df > 15).sum(axis=1)
    above = ((delta_df > 5) & (delta_df <= 15)).sum(axis=1)
    in_line = ((delta_df >= -5) & (delta_df <= 5)).sum(axis=1)
    below = ((delta_df >= -15) & (delta_df < -5)).sum(axis=1)
    oversold_rel = (delta_df < -15).sum(axis=1)
    coverage_count = stock_rsi_df.notna().sum(axis=1)

    ts_df = pd.DataFrame(
        {
            "spy_rsi": spy_aligned.round(2),
            "oversold_rel": oversold_rel,
            "below": below,
            "in_line": in_line,
            "above": above,
            "outperforming": outperforming,
            "pct_oversold_rel": (oversold_rel / coverage_count.replace(0, pd.NA) * 100).astype(float).round(2),
            "median_rsi": stock_rsi_df.median(axis=1).round(2),
            "mean_rsi": stock_rsi_df.mean(axis=1).round(2),
            "coverage_count": coverage_count,
        },
        index=common_dates,
    )

    return {
        "timeseries": ts_df,
        "stock_rsi_df": stock_rsi_df,
        "stock_delta_df": delta_df,
    }