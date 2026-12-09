#!/usr/bin/env python3
"""
parse_vix6m.py — Fetch CBOE VIX6M (6-Month Volatility Index) from
CBOE's CDN and compute daily + summary statistics for the past 6 months.

VIX6M measures the market's expectation of 6-month S&P 500 volatility,
derived from SPX options expiring 6–9 months out. It is the long end
of the VIX term structure.

Usage:
    python parse_vix6m.py
"""

import csv
import io
import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# --- Config ---
BASE_DIR = Path("/Users/adamlokhandwalla/Documents/A2Zchambers/Jordy Visser")
OUTPUT_FILE = BASE_DIR / "vix6m_data.json"
URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX6M_History.csv"
LOOKBACK_DAYS = 183  # ~6 months


def fetch_csv(url: str) -> str:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.text


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear interpolation percentile (same as numpy default)."""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = (p / 100) * (n - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def parse(csv_text: str) -> dict:
    reader = csv.DictReader(io.StringIO(csv_text))
    all_rows = []
    for row in reader:
        date_raw = row.get("DATE", "")
        try:
            dt = datetime.strptime(date_raw, "%m/%d/%Y")
        except (ValueError, TypeError):
            continue
        all_rows.append({
            "date": dt.strftime("%Y-%m-%d"),
            "dt": dt,
            "open": float(row["OPEN"]),
            "high": float(row["HIGH"]),
            "low": float(row["LOW"]),
            "close": float(row["CLOSE"]),
        })

    if not all_rows:
        return {}

    # Filter to last 6 months
    cutoff = datetime.now() - timedelta(days=LOOKBACK_DAYS)
    rows = [r for r in all_rows if r["dt"] >= cutoff]

    if not rows:
        return {}

    # --- Build daily observations with computed fields ---
    observations = []
    for i, r in enumerate(rows):
        prev_close = rows[i - 1]["close"] if i > 0 else r["open"]
        change = r["close"] - prev_close
        change_pct = (change / prev_close * 100) if prev_close else 0.0
        intraday_range = r["high"] - r["low"]
        observations.append({
            "date": r["date"],
            "open": r["open"],
            "high": r["high"],
            "low": r["low"],
            "close": r["close"],
            "change": round(change, 4),
            "change_pct": round(change_pct, 4),
            "intraday_range": round(intraday_range, 4),
        })

    # --- Summary statistics over the 6-month window ---
    closes = [r["close"] for r in rows]
    highs = [r["high"] for r in rows]
    lows = [r["low"] for r in rows]
    sorted_closes = sorted(closes)
    n = len(closes)

    mean = sum(closes) / n
    variance = sum((x - mean) ** 2 for x in closes) / (n - 1) if n > 1 else 0
    std_dev = math.sqrt(variance)

    # Daily returns for volatility calc
    daily_returns = []
    for i in range(1, n):
        if rows[i - 1]["close"] != 0:
            daily_returns.append(rows[i]["close"] / rows[i - 1]["close"] - 1)

    mean_ret = sum(daily_returns) / len(daily_returns) if daily_returns else 0
    var_ret = sum((r - mean_ret) ** 2 for r in daily_returns) / (len(daily_returns) - 1) if len(daily_returns) > 1 else 0
    daily_vol = math.sqrt(var_ret)
    annualized_vol = daily_vol * math.sqrt(252)

    summary = {
        "period_start": rows[0]["date"],
        "period_end": rows[-1]["date"],
        "trading_days": n,
        "latest_close": closes[-1],
        "max_close": max(closes),
        "min_close": min(closes),
        "max_high": max(highs),
        "min_low": min(lows),
        "range": round(max(closes) - min(closes), 4),
        "average_close": round(mean, 4),
        "median_close": round(percentile(sorted_closes, 50), 4),
        "quartile_1": round(percentile(sorted_closes, 25), 4),
        "quartile_3": round(percentile(sorted_closes, 75), 4),
        "std_dev_close": round(std_dev, 4),
        "daily_volatility": round(daily_vol, 6),
        "annualized_volatility": round(annualized_vol, 6),
        "total_return_pct": round((closes[-1] / closes[0] - 1) * 100, 4),
        "avg_intraday_range": round(sum(r["high"] - r["low"] for r in rows) / n, 4),
        "max_intraday_range": round(max(r["high"] - r["low"] for r in rows), 4),
        "up_days": sum(1 for o in observations if o["change"] > 0),
        "down_days": sum(1 for o in observations if o["change"] < 0),
        "flat_days": sum(1 for o in observations if o["change"] == 0),
    }

    # --- Context / interpretation ---
    context = {
        "what_is_vix6m": (
            "The CBOE S&P 500 6-Month Volatility Index (VIX6M) is an estimate of "
            "the expected 6-month volatility of the S&P 500 Index, derived from "
            "SPX options expiring 6-9 months in the future. It is the long end of "
            "the VIX term structure."
        ),
        "how_to_read": {
            "below_15": "Low expected volatility — market is complacent",
            "15_to_20": "Normal/neutral volatility regime",
            "20_to_30": "Elevated volatility — some uncertainty priced in",
            "above_30": "High expected volatility — significant uncertainty or stress",
        },
        "term_structure_note": (
            "VIX6M is typically HIGHER than VIX (30-day) in a normal (contango) "
            "term structure, reflecting that longer-dated options embed more "
            "uncertainty. If VIX6M < VIX, the term structure is inverted, "
            "often signaling a near-term event or crisis."
        ),
        "comparison_to_vix": (
            "VIX6M moves less than VIX day-to-day because it reflects a longer "
            "horizon. A rising VIX6M while VIX is flat suggests the market is "
            "bracing for future stress, not current stress."
        ),
    }

    return {
        "index_name": "CBOE S&P 500 6-Month Volatility Index (VIX6M)",
        "ticker": "VIX6M",
        "units": "Annualized expected volatility (percentage points)",
        "frequency": "Daily",
        "source": "cdn.cboe.com (official CBOE CDN)",
        "summary": summary,
        "context": context,
        "observations": observations,
    }


if __name__ == "__main__":
    logger.info("Fetching VIX6M from CBOE CDN...")

    try:
        csv_text = fetch_csv(URL)
        results = parse(csv_text)
    except Exception as e:
        logger.error(f"Failed: {e}")
        raise SystemExit(1)

    if not results:
        logger.error("No data extracted.")
        raise SystemExit(1)

    results["fetched_at"] = datetime.now(timezone.utc).isoformat()

    tmp = OUTPUT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    tmp.rename(OUTPUT_FILE)

    s = results["summary"]
    logger.info(f"\nSaved to {OUTPUT_FILE}")
    logger.info(f"  {s['trading_days']} trading days ({s['period_start']} → {s['period_end']})")
    logger.info(f"  Latest close: {s['latest_close']}")
    logger.info(f"  Range: {s['min_close']} – {s['max_close']}")
    logger.info(f"  Median: {s['median_close']}  |  Mean: {s['average_close']}")
    logger.info(f"  Q1: {s['quartile_1']}  |  Q3: {s['quartile_3']}")
    logger.info(f"  Std Dev: {s['std_dev_close']}  |  Ann. Vol: {s['annualized_volatility']:.4f}")
    logger.info(f"  Up days: {s['up_days']}  |  Down days: {s['down_days']}")   