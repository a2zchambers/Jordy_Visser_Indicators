"""Fetch DXY daily prices via yfinance and compute the 20-day simple moving average."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import pandas as pd
import yfinance as yf

DXY_TICKER = "DX-Y.NYB"
SMA_WINDOW = 20


def get_dxy_20dma(lookback_days: int = 90) -> pd.DataFrame:
    """Return a DataFrame of DXY closes with 20d SMA and % distance from SMA."""
    end_dt = datetime.now(timezone.utc) + timedelta(days=1)
    start_dt = end_dt - timedelta(days=lookback_days)

    df = yf.download(
        DXY_TICKER,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {DXY_TICKER}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    price_col = "Close" if "Close" in df.columns else "Adj Close"
    out = pd.DataFrame(index=df.index)
    out["close"] = pd.to_numeric(df[price_col], errors="coerce")
    out = out.dropna(subset=["close"])

    out["sma_20"] = out["close"].rolling(window=SMA_WINDOW, min_periods=SMA_WINDOW).mean()
    out["pct_vs_sma_20"] = ((out["close"] - out["sma_20"]) / out["sma_20"]) * 100.0
    out["above_sma_20"] = out["close"] > out["sma_20"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute DXY 20-day moving average.")
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=90,
        help="Calendar lookback days to fetch (default: 90).",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=10,
        help="Number of recent trading rows to print (default: 10).",
    )
    args = parser.parse_args()

    df = get_dxy_20dma(lookback_days=args.lookback_days)
    latest = df.dropna(subset=["sma_20"]).iloc[-1]
    latest_date = df.dropna(subset=["sma_20"]).index[-1]

    print(f"Ticker:         {DXY_TICKER}")
    print(f"As of Date:     {latest_date.strftime('%Y-%m-%d')}")
    print(f"Latest Close:   {latest['close']:.4f}")
    print(f"20-Day SMA:     {latest['sma_20']:.4f}")
    print(f"Spread (%):     {latest['pct_vs_sma_20']:+.2f}%")
    print(f"Above 20d SMA:  {bool(latest['above_sma_20'])}\n")

    print(df.tail(args.tail).to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()