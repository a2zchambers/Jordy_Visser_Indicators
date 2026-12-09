"""
xli.py — US ETF holdings definition and multi-horizon RSI (14d, 20d, 50d, 200d)
calculator for XLI (Industrial Select Sector SPDR Fund).

Setup & Usage:
1. Install dependencies if needed:
       pip install pandas yfinance
2. Run directly to inspect XLI constituent and aggregate RSI across 14d, 20d, 50d, 200d:
       python xli.py
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import yfinance as yf

ETF_SYMBOL = "XLI"
SECTOR_NAME = "Industrials"
RSI_WINDOWS: tuple[int, ...] = (14, 20, 50, 200)

HOLDINGS: list[dict[str, Any]] = [
    {"ticker": "GE", "company": "GE Aerospace", "weight": 8.45},
    {"ticker": "CAT", "company": "Caterpillar Inc", "weight": 6.80},
    {"ticker": "RTX", "company": "RTX Corp", "weight": 5.35},
    {"ticker": "UBER", "company": "Uber Technologies Inc", "weight": 4.90},
    {"ticker": "UNP", "company": "Union Pacific Corp", "weight": 4.45},
    {"ticker": "HON", "company": "Honeywell International Inc", "weight": 4.30},
    {"ticker": "ETN", "company": "Eaton Corp PLC", "weight": 4.15},
    {"ticker": "PH", "company": "Parker-Hannifin Corp", "weight": 3.45},
    {"ticker": "BA", "company": "Boeing Co", "weight": 3.20},
    {"ticker": "ITW", "company": "Illinois Tool Works Inc", "weight": 3.05},
]

TICKERS: list[str] = [item["ticker"] for item in HOLDINGS]
WEIGHTS: dict[str, float] = {item["ticker"]: float(item["weight"]) for item in HOLDINGS}
COMPANIES: dict[str, str] = {item["ticker"]: str(item["company"]) for item in HOLDINGS}


def compute_rsi_series(closes: pd.Series, window: int) -> pd.Series:
    """Compute rolling RSI series for a given lookback window."""
    s = pd.to_numeric(closes, errors="coerce").dropna()
    if len(s) <= window:
        return pd.Series(dtype=float)

    delta = s.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta.clip(upper=0.0))

    avg_gain = gains.rolling(window=window, min_periods=window).mean()
    avg_loss = losses.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, pd.NA)
    return 100.0 - (100.0 / (1.0 + rs))


def fetch_closes_by_ticker(
    tickers: list[str] | None = None,
    period: str = "2y",
) -> dict[str, pd.Series]:
    """Download daily close prices via yfinance for unique US tickers."""
    target_list = tickers if tickers is not None else TICKERS
    unique_tickers = sorted({str(t).strip().upper() for t in target_list if str(t).strip()})
    if not unique_tickers:
        return {}

    df = yf.download(
        tickers=unique_tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    closes_map: dict[str, pd.Series] = {}
    if df is None or df.empty:
        return closes_map

    if isinstance(df.columns, pd.MultiIndex):
        level0 = set(df.columns.get_level_values(0))
        for tkr in unique_tickers:
            if tkr in level0 and "Close" in df[tkr]:
                series = pd.to_numeric(df[tkr]["Close"], errors="coerce").dropna()
                if not series.empty:
                    closes_map[tkr] = series
    elif "Close" in df.columns:
        tkr = unique_tickers[0]
        series = pd.to_numeric(df["Close"], errors="coerce").dropna()
        if not series.empty:
            closes_map[tkr] = series

    return closes_map


def compute_holdings_rsi(
    closes_by_ticker: dict[str, pd.Series] | None = None,
    windows: tuple[int, ...] = RSI_WINDOWS,
    period: str = "2y",
) -> pd.DataFrame:
    """Return a DataFrame with 14d, 20d, 50d, and 200d RSI for each XLI holding."""
    if closes_by_ticker is None:
        closes_by_ticker = fetch_closes_by_ticker(TICKERS, period=period)

    rows: list[dict[str, Any]] = []
    for item in HOLDINGS:
        tkr = item["ticker"]
        closes = closes_by_ticker.get(tkr, pd.Series(dtype=float))
        row: dict[str, Any] = {
            "ETF": ETF_SYMBOL,
            "Ticker": tkr,
            "Company": item["company"],
            "Weight (%)": item["weight"],
            "Bars": len(closes),
        }
        for w in windows:
            s_rsi = compute_rsi_series(closes, window=w).dropna()
            row[f"RSI {w}d"] = round(float(s_rsi.iloc[-1]), 2) if not s_rsi.empty else None
        rows.append(row)

    return pd.DataFrame(rows)


def compute_etf_breadth_summary(
    holdings_rsi_df: pd.DataFrame,
    windows: tuple[int, ...] = RSI_WINDOWS,
) -> dict[str, Any]:
    """Aggregate weight-weighted RSI, simple mean RSI, and % above 50 across windows."""
    summary: dict[str, Any] = {
        "ETF": ETF_SYMBOL,
        "Sector": SECTOR_NAME,
        "Total Holdings": len(HOLDINGS),
    }

    for w in windows:
        col = f"RSI {w}d"
        if col not in holdings_rsi_df.columns:
            summary[f"Weighted RSI {w}d"] = None
            summary[f"Mean RSI {w}d"] = None
            summary[f"% > 50 ({w}d)"] = None
            summary[f"Valid ({w}d)"] = f"0/{len(HOLDINGS)}"
            continue

        valid = holdings_rsi_df.dropna(subset=[col, "Weight (%)"]).copy()
        if valid.empty:
            summary[f"Weighted RSI {w}d"] = None
            summary[f"Mean RSI {w}d"] = None
            summary[f"% > 50 ({w}d)"] = None
            summary[f"Valid ({w}d)"] = f"0/{len(HOLDINGS)}"
            continue

        total_w = float(valid["Weight (%)"].sum())
        weighted_val = (
            float((valid[col] * valid["Weight (%)"]).sum() / total_w)
            if total_w > 0
            else float(valid[col].mean())
        )
        summary[f"Weighted RSI {w}d"] = round(weighted_val, 2)
        summary[f"Mean RSI {w}d"] = round(float(valid[col].mean()), 2)
        summary[f"% > 50 ({w}d)"] = round(float((valid[col] > 50.0).mean() * 100.0), 1)
        summary[f"Valid ({w}d)"] = f"{len(valid)}/{len(HOLDINGS)}"

    return summary


def get_xli_rsi_payload(
    closes_by_ticker: dict[str, pd.Series] | None = None,
    windows: tuple[int, ...] = RSI_WINDOWS,
    period: str = "2y",
) -> dict[str, Any]:
    """Convenience helper returning both holdings table and ETF breadth summary."""
    holdings_df = compute_holdings_rsi(
        closes_by_ticker=closes_by_ticker,
        windows=windows,
        period=period,
    )
    summary = compute_etf_breadth_summary(holdings_df, windows=windows)
    return {
        "etf": ETF_SYMBOL,
        "sector": SECTOR_NAME,
        "holdings": holdings_df,
        "summary": summary,
    }


if __name__ == "__main__":
    payload = get_xli_rsi_payload(period="2y")
    print(f"=== {payload['etf']} ({payload['sector']}) Holdings RSI ===")
    print(payload["holdings"].to_string(index=False))
    print("\n=== XLI Breadth Summary ===")
    for k, v in payload["summary"].items():
        print(f"{k}: {v}")