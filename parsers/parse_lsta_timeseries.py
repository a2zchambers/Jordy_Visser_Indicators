#!/usr/bin/env python3
"""
parse_lsta_timeseries.py — Fetch daily index levels for the
Morningstar LSTA US Leveraged Loan (TR, USD) and save to JSON.

Tries multiple API endpoints since Morningstar rotates domains.

Usage:
    python parse_lsta_timeseries.py
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from curl_cffi import requests as cffi_requests

# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# --- Config ---
BASE_DIR = Path("/Users/adamlokhandwalla/Documents/A2Zchambers/Jordy Visser")
OUTPUT_FILE = BASE_DIR / "lsta_timeseries.json"

MORNINGSTAR_ID = "F00001EACT"
CURRENCY = "USD"
LOOKBACK_DAYS = 183  # ~6 months


def fetch_via_us_api() -> dict:
    """Try the US chartservice API (different response format)."""
    start_date = (datetime.now() - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")

    url = "https://www.us-api.morningstar.com/QS-markets/chartservice/v2/timeseries"
    params = {
        "query": f"{MORNINGSTAR_ID}:totalReturn,nav",
        "frequency": "d",
        "startDate": start_date,
        "endDate": end_date,
        "trackMarketData": "3.6.5",
        "instid": "DOTCOM",
    }

    resp = cffi_requests.get(url, params=params, impersonate="chrome", timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_via_lt() -> dict:
    """Try the lt.morningstar.com endpoint (same format as old co.uk)."""
    start_date = (datetime.now() - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")

    url = "https://lt.morningstar.com/api/rest.svc/timeseries_price/t92wz0sj7c"
    params = {
        "currencyId": CURRENCY,
        "idtype": "Morningstar",
        "frequency": "daily",
        "outputType": "JSON",
        "startDate": start_date,
        "id": f"{MORNINGSTAR_ID}]2]0]FO{CURRENCY}$$ALL",
    }

    resp = cffi_requests.get(url, params=params, impersonate="chrome", timeout=30)
    resp.raise_for_status()
    return resp.json()


def parse_us_api(raw: dict) -> list[dict]:
    """Parse the us-api.morningstar.com response format.
    
    Response structure varies, but typically contains a list of
    data points with dates and values.
    """
    observations = []

    # Try common response structures
    # Structure 1: {"data": [{"date": "...", "value": ...}]}
    if "data" in raw and isinstance(raw["data"], list):
        for point in raw["data"]:
            date = point.get("date") or point.get("Date") or point.get("EndDate", "")
            value = point.get("value") or point.get("Value") or point.get("nav")
            if date and value is not None:
                observations.append({"date": str(date)[:10], "value": float(value)})

    # Structure 2: nested under series
    elif "series" in raw:
        for series in raw.get("series", []):
            points = series.get("dataPoints") or series.get("data") or []
            for point in points:
                date = point.get("date") or point.get("Date", "")
                value = point.get("value") or point.get("Value", None)
                if date and value is not None:
                    observations.append({"date": str(date)[:10], "value": float(value)})

    # Structure 3: top-level list
    elif isinstance(raw, list):
        for point in raw:
            date = point.get("date") or point.get("Date", "")
            value = point.get("value") or point.get("Value", None)
            if date and value is not None:
                observations.append({"date": str(date)[:10], "value": float(value)})

    return observations


def parse_lt_api(raw: dict) -> list[dict]:
    """Parse the lt.morningstar.com / tools.morningstar.co.uk response format.
    
    Response structure:
    {
      "TimeSeries": {
        "Security": [
          {
            "HistoryDetail": [
              {"EndDate": "2026-05-14T00:00:00", "Value": 4312.45},
              ...
            ]
          }
        ]
      }
    }
    """
    observations = []
    try:
        security = raw["TimeSeries"]["Security"][0]
        history = security["HistoryDetail"]
    except (KeyError, IndexError, TypeError):
        return observations

    for point in history:
        date_str = point.get("EndDate", "")
        value = point.get("Value")
        if date_str and value is not None:
            observations.append({
                "date": date_str[:10],
                "value": float(value),
            })

    return observations


def fetch_timeseries() -> tuple[list[dict], str]:
    """Try multiple endpoints, return (observations, source_name)."""
    errors = []

    # Attempt 1: US API
    try:
        logger.info("  Trying us-api.morningstar.com...")
        raw = fetch_via_us_api()
        obs = parse_us_api(raw)
        if obs:
            logger.info(f"  US API: {len(obs)} observations")
            return obs, "us-api.morningstar.com"
        errors.append("us-api: no data in response")
        logger.warning(f"  us-api: no data parsed. Keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")
    except Exception as e:
        errors.append(f"us-api: {e}")
        logger.warning(f"  us-api failed: {e}")

    # Attempt 2: lt.morningstar.com
    try:
        logger.info("  Trying lt.morningstar.com...")
        raw = fetch_via_lt()
        obs = parse_lt_api(raw)
        if obs:
            logger.info(f"  lt.morningstar.com: {len(obs)} observations")
            return obs, "lt.morningstar.com"
        errors.append("lt: no data in response")
        logger.warning(f"  lt: no data parsed. Keys: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")
    except Exception as e:
        errors.append(f"lt: {e}")
        logger.warning(f"  lt.morningstar.com failed: {e}")

    raise ConnectionError(f"All endpoints failed:\n  " + "\n  ".join(errors))


if __name__ == "__main__":
    logger.info("Fetching LSTA US Leveraged Loan time series...")

    try:
        observations, source = fetch_timeseries()
    except Exception as e:
        logger.error(f"Failed: {e}")
        logger.error("\nIf all endpoints fail, find the current API via:")
        logger.error("  1. Open the overview page in Chrome")
        logger.error("  2. F12 → Network → filter XHR/Fetch")
        logger.error("  3. Reload, find the request returning chart data")
        logger.error("  4. Copy the URL and update this script")
        raise SystemExit(1)

    results = {
        "index_name": "Morningstar LSTA US Leveraged Loan (TR, USD)",
        "morningstar_id": MORNINGSTAR_ID,
        "currency": CURRENCY,
        "source": source,
        "start_date": observations[0]["date"],
        "end_date": observations[-1]["date"],
        "observations": observations,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }

    # Atomic write
    tmp = OUTPUT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    tmp.rename(OUTPUT_FILE)

    logger.info(f"\nSaved to {OUTPUT_FILE}")
    logger.info(f"  Source: {source}")
    logger.info(f"  {len(observations)} observations")
    logger.info(f"  {observations[0]['date']} → {observations[-1]['date']}")
    logger.info(f"  Latest: {observations[-1]['value']}")