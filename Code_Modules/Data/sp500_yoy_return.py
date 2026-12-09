"""Trailing 12-month (252-trading-day) S&P 500 price and total return module."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

TRADING_DAYS_PER_YEAR = 252


def compute_sp500_yoy_return(
    start: str = "2024-01-01",
    end: str | None = None,
    periods: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Fetch ^GSPC and SPY daily history and compute 252-day rolling YoY returns.

    - `spx_yoy_price_return`: Trailing price return from `^GSPC` unadjusted closes.
    - `spy_yoy_total_return`: Trailing total return from `SPY` dividend-adjusted closes.
    """
    spx_df = yf.download("^GSPC", start=start, end=end, auto_adjust=False, progress=False)
    spy_df = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)

    spx_close = spx_df["Close"].squeeze().rename("spx_close")
    spy_adj_close = spy_df["Close"].squeeze().rename("spy_adj_close")

    out = pd.DataFrame({"spx_close": spx_close, "spy_adj_close": spy_adj_close})
    out["spx_yoy_price_return"] = out["spx_close"].pct_change(periods) * 100.0
    out["spy_yoy_total_return"] = out["spy_adj_close"].pct_change(periods) * 100.0

    return out.dropna(how="all")


def get_latest_sp500_yoy(start: str = "2024-01-01") -> dict[str, float | str]:
    """Return the most recent non-null YoY return metrics for daily checks."""
    df = compute_sp500_yoy_return(start=start).dropna(
        subset=["spx_yoy_price_return", "spy_yoy_total_return"]
    )
    latest = df.iloc[-1]
    as_of = df.index[-1].strftime("%Y-%m-%d")

    return {
        "as_of": as_of,
        "spx_close": float(latest["spx_close"]),
        "spx_yoy_price_return_pct": float(latest["spx_yoy_price_return"]),
        "spy_adj_close": float(latest["spy_adj_close"]),
        "spy_yoy_total_return_pct": float(latest["spy_yoy_total_return"]),
    }


if __name__ == "__main__":
    history = compute_sp500_yoy_return(start="2024-10-01")
    print(history.tail(5).round(2))
    print("\nLatest snapshot:", get_latest_sp500_yoy(start="2024-10-01"))