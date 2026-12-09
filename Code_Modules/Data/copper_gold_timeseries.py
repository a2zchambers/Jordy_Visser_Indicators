"""Build and save a daily Copper/Gold (HG=F / GC=F) ratio time series with 20d SMA."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

try:
    ROOT_DIR = Path(__file__).resolve().parents[2] if "Code_Modules" in Path(__file__).parts else Path(__file__).resolve().parent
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
GOLD_TICKER = "GC=F"
SMA_WINDOW = 20


def _fetch_close_series(ticker: str, lookback_days: int) -> pd.Series:
    end_dt = datetime.now(timezone.utc) + timedelta(days=1)
    start_dt = end_dt - timedelta(days=lookback_days)

    df = yf.download(
        ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"No historical price data returned for {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    price_col = "Close" if "Close" in df.columns else "Adj Close"
    series = pd.to_numeric(df[price_col], errors="coerce").dropna()
    series.index = pd.to_datetime(series.index).tz_localize(None).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def build_copper_gold_timeseries(
    lookback_days: int = 365,
    scale_by_1000: bool = True,
) -> dict:
    """Build a structured time-series dictionary for Copper/Gold ratio and 20-day SMA."""
    copper = _fetch_close_series(COPPER_TICKER, lookback_days=lookback_days)
    gold = _fetch_close_series(GOLD_TICKER, lookback_days=lookback_days)

    aligned = pd.DataFrame({"copper": copper, "gold": gold}).dropna(subset=["copper", "gold"])
    aligned = aligned[aligned["gold"] != 0].sort_index()

    if aligned.empty:
        raise RuntimeError("No overlapping trading dates found for Copper and Gold.")

    raw_ratio = aligned["copper"] / aligned["gold"]
    aligned["raw_ratio"] = raw_ratio
    aligned["ratio"] = raw_ratio * 1000.0 if scale_by_1000 else raw_ratio
    aligned["sma_20"] = aligned["ratio"].rolling(window=SMA_WINDOW, min_periods=SMA_WINDOW).mean()
    aligned["pct_vs_sma_20"] = (
        (aligned["ratio"] - aligned["sma_20"]) / aligned["sma_20"]
    ) * 100.0
    aligned["above_sma_20"] = aligned["ratio"] > aligned["sma_20"]

    records: list[dict] = []
    for dt, row in aligned.iterrows():
        records.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "copper": round(float(row["copper"]), 4),
                "gold": round(float(row["gold"]), 2),
                "raw_ratio": round(float(row["raw_ratio"]), 6),
                "ratio": round(float(row["ratio"]), 4),
                "sma_20": None if pd.isna(row["sma_20"]) else round(float(row["sma_20"]), 4),
                "pct_vs_sma_20": (
                    None if pd.isna(row["pct_vs_sma_20"]) else round(float(row["pct_vs_sma_20"]), 2)
                ),
                "above_sma_20": None if pd.isna(row["sma_20"]) else bool(row["above_sma_20"]),
            }
        )

    valid_tail = aligned.dropna(subset=["sma_20"])
    latest = valid_tail.iloc[-1] if not valid_tail.empty else aligned.iloc[-1]
    latest_date = valid_tail.index[-1].strftime("%Y-%m-%d") if not valid_tail.empty else aligned.index[-1].strftime("%Y-%m-%d")

    return {
        "pair": f"{COPPER_TICKER}/{GOLD_TICKER}",
        "copper_ticker": COPPER_TICKER,
        "gold_ticker": GOLD_TICKER,
        "scaled_by_1000": scale_by_1000,
        "sma_window": SMA_WINDOW,
        "as_of": latest_date,
        "num_dates": len(records),
        "latest": {
            "date": latest_date,
            "copper": round(float(latest["copper"]), 4),
            "gold": round(float(latest["gold"]), 2),
            "ratio": round(float(latest["ratio"]), 4),
            "sma_20": None if pd.isna(latest["sma_20"]) else round(float(latest["sma_20"]), 4),
            "pct_vs_sma_20": (
                None if pd.isna(latest["pct_vs_sma_20"]) else round(float(latest["pct_vs_sma_20"]), 2)
            ),
            "above_sma_20": None if pd.isna(latest["sma_20"]) else bool(latest["above_sma_20"]),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeseries": records,
    }


def run_copper_gold_pipeline(
    lookback_days: int = 365,
    scale_by_1000: bool = True,
    output_file: Path | str | None = None,
) -> Path:
    """Run the Copper/Gold time-series builder and persist JSON to disk."""
    out_path = (
        Path(output_file)
        if output_file is not None
        else DEFAULT_OUT_DIR / "copper_gold_timeseries.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = build_copper_gold_timeseries(
        lookback_days=lookback_days,
        scale_by_1000=scale_by_1000,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Copper/Gold ratio time-series JSON for the dashboard."
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=365,
        help="Calendar lookback days to fetch (default: 365).",
    )
    parser.add_argument(
        "--raw-ratio",
        action="store_true",
        help="Store unscaled copper/gold ratio instead of multiplying by 1000.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional custom output JSON path.",
    )
    args = parser.parse_args()

    saved_path = run_copper_gold_pipeline(
        lookback_days=args.lookback_days,
        scale_by_1000=not args.raw_ratio,
        output_file=args.output or None,
    )
    data = json.loads(saved_path.read_text(encoding="utf-8"))
    latest = data["latest"]
    print(f"Saved {data['num_dates']} trading days to: {saved_path}")
    print(
        f"As of {latest['date']} | Ratio: {latest['ratio']} | "
        f"20d SMA: {latest['sma_20']} | Spread: {latest['pct_vs_sma_20']}%"
    )


if __name__ == "__main__":
    main()