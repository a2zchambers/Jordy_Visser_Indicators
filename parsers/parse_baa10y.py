#!/usr/bin/env python3
"""
parse_baa10y.py — Fetch BAA10Y (Baa Corporate Yield minus 10Y Treasury)
from FRED and save the past 6 months of data to JSON.

Usage:
    python parse_baa10y.py
"""

import csv
import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import requests

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y"
OUTPUT_FILE = Path(__file__).parent / "baa10y_data.json"
LOOKBACK_DAYS = 183  # ~6 months


def fetch_csv(url: str) -> str:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.text


def parse(csv_text: str) -> dict:
    reader = csv.DictReader(io.StringIO(csv_text))
    all_rows = [
        row for row in reader
        if row.get("BAA10Y") and row["BAA10Y"] != "."
    ]

    if not all_rows:
        return {}

    # Filter to last 6 months
    cutoff = datetime.now() - timedelta(days=LOOKBACK_DAYS)
    cutoff_str = cutoff.strftime("%Y-%m-%d")

    recent_rows = [
        row for row in all_rows
        if row["observation_date"] >= cutoff_str
    ]

    return {
        "series_id": "BAA10Y",
        "series_name": "Moody's Seasoned Baa Corporate Bond Yield Relative to Yield on 10-Year Treasury Constant Maturity",
        "units": "Percent",
        "frequency": "Daily",
        "start_date": recent_rows[0]["observation_date"],
        "end_date": recent_rows[-1]["observation_date"],
        "observations": [
            {"date": r["observation_date"], "value": float(r["BAA10Y"])}
            for r in recent_rows
        ],
    }


if __name__ == "__main__":
    print("Fetching BAA10Y from FRED...")
    csv_text = fetch_csv(URL)
    results = parse(csv_text)

    if not results:
        print("No data extracted – endpoint may have changed.")
    else:
        OUTPUT_FILE.write_text(json.dumps(results, indent=2))
        print(f"Saved to {OUTPUT_FILE}")
        print(f"  {len(results['observations'])} observations")
        print(f"  {results['start_date']} → {results['end_date']}")   