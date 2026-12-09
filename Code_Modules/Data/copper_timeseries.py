"""Fetch and save a daily Copper (HG=F) time series with 20d SMA."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

try:
    ROOT_DIR = (
        Path(__file__).resolve().parents[2]
        if "Code_Modules" in Path(__file__).parts
        else Path(__file__).resolve().parent
    )
except NameError:
    ROOT_DIR = Path.cwd()

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from config import Parsed_Data

    DEFAULT_OUT_DIR = Path(getattr(Parsed_Data, "DIR", ROOT_DIR / "Parsed_Data"))
except Exception:
    DEFAULT_OUT_DIR = ROOT_DIR / "Parsed_Data"

COPPER_TICKER = "HG=F"
SMA_WINDOW = 20


def build_copper_timeseries(lookback_days: int = 365) -> dict:
    """Build a structured daily time-series payload for Copper (HG=F)."""
    end_dt = datetime.now(timezone.utc) + timedelta(days=1)
    start_dt = end_dt - timedelta(days=int(lookback_days))

    df = yf.download(
        COPPER_TICKER,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"No historical price data returned for {COPPER_TICKER}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    price_col = "Close" if "Close" in df.columns else "Adj Close"
    s = pd.to_numeric(df[price_col], errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()

    c_df = pd.DataFrame({"copper": s})
    c_df["sma_20"] = c_df["copper"].rolling(window=SMA_WINDOW, min_periods=SMA_WINDOW).mean()

    records = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "copper": round(float(row["copper"]), 4),
            "sma_20": None if pd.isna(row["sma_20"]) else round(float(row["sma_20"]), 4),
        }
        for dt, row in c_df.iterrows()
    ]

    latest_row = c_df.iloc[-1]
    return {
        "ticker": COPPER_TICKER,
        "lookback_days": int(lookback_days),
        "sma_window": SMA_WINDOW,
        "as_of": c_df.index[-1].strftime("%Y-%m-%d"),
        "num_dates": len(records),
        "latest": {
            "date": c_df.index[-1].strftime("%Y-%m-%d"),
            "copper": round(float(latest_row["copper"]), 4),
            "sma_20": (
                None if pd.isna(latest_row["sma_20"]) else round(float(latest_row["sma_20"]), 4)
            ),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeseries": records,
    }


def run_copper_pipeline(
    lookback_days: int = 365,
    output_file: Path | str | None = None,
) -> Path:
    """Build and save Copper time series JSON to Parsed_Data/copper_timeseries.json."""
    out_path = (
        Path(output_file)
        if output_file is not None
        else DEFAULT_OUT_DIR / "copper_timeseries.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_copper_timeseries(lookback_days=lookback_days)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Copper (HG=F) time-series JSON.")
    parser.add_argument("--lookback-days", type=int, default=365, help="Calendar lookback days.")
    parser.add_argument("--output", type=str, default="", help="Optional output JSON path.")
    args = parser.parse_args()

    saved = run_copper_pipeline(lookback_days=args.lookback_days, output_file=args.output or None)
    data = json.loads(saved.read_text(encoding="utf-8"))
    print(f"Saved {data['num_dates']} Copper trading days to: {saved} (Latest: {data['latest']['copper']})")


if __name__ == "__main__":
    main()