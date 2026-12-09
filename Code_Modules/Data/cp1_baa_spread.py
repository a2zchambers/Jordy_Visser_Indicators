#!/usr/bin/env python3
"""
cp1_baa_spread.py — Fetch BAA10Y (Moody's Baa Corporate Bond Yield minus 10-Year Treasury)
from FRED (https://fred.stlouisfed.org/series/BAA10Y) and save the past year's
daily time series to Parsed_Data/baa10y_data.json.

Usage:
    python cp1_baa_spread.py
    python cp1_baa_spread.py --lookback-days 365
    python cp1_baa_spread.py --offline
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import ssl
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

try:
    import certifi
except ImportError:
    certifi = None

SERIES_ID = "BAA10Y"
SERIES_PAGE_URL = "https://fred.stlouisfed.org/series/BAA10Y"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
LOOKBACK_DAYS = 365


def _resolve_default_output() -> Path:
    """Resolve Parsed_Data/baa10y_data.json regardless of whether run from root or Code_Modules/Data/."""
    here = Path(__file__).resolve().parent
    for candidate_root in (here, here.parent, here.parent.parent):
        parsed_dir = candidate_root / "Parsed_Data"
        if parsed_dir.is_dir():
            return parsed_dir / "baa10y_data.json"
    return here / "baa10y_data.json"


OUTPUT_FILE = _resolve_default_output()


def _ca_bundle() -> str | bool:
    return certifi.where() if certifi is not None else True


def _build_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def fetch_csv(
    lookback_days: int = LOOKBACK_DAYS,
    timeout: tuple[int, int] = (10, 60),
    retries: int = 3,
) -> str:
    """Download BAA10Y CSV from FRED with retries, fallback URL, and SSL handling."""
    start_str = (
        datetime.now(timezone.utc) - timedelta(days=int(lookback_days) + 10)
    ).strftime("%Y-%m-%d")

    # Direct series CSV first (often served faster from FRED's static/cache layer),
    # followed by date-filtered query URL.
    candidate_urls = [
        f"{FRED_CSV_URL}?id={SERIES_ID}",
        f"{FRED_CSV_URL}?id={SERIES_ID}&cosd={start_str}",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/csv,text/plain,*/*;q=0.8",
    }

    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        for url in candidate_urls:
            try:
                resp = requests.get(
                    url,
                    headers=headers,
                    timeout=timeout,
                    verify=_ca_bundle(),
                )
                resp.raise_for_status()
                text = resp.text or ""
                if len(text.strip()) > 20 and "<html" not in text.lower()[:200]:
                    return text
            except requests.exceptions.SSLError:
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(
                        req, context=_build_ssl_context(), timeout=timeout[1]
                    ) as r:
                        text = r.read().decode("utf-8")
                        if len(text.strip()) > 20 and "<html" not in text.lower()[:200]:
                            return text
                except Exception as ssl_exc:
                    last_exc = ssl_exc
            except Exception as exc:
                last_exc = exc

        if attempt < retries:
            sleep_sec = 2 * attempt
            print(
                f"Attempt {attempt}/{retries} timed out/failed; retrying in {sleep_sec}s..."
            )
            time.sleep(sleep_sec)

    raise RuntimeError(
        f"Failed to fetch {SERIES_ID} CSV from FRED after {retries} attempts."
    ) from last_exc


def parse(csv_text: str, lookback_days: int = LOOKBACK_DAYS) -> dict:
    """Parse FRED CSV text into a structured 1-year time series dictionary."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return {}

    date_col = (
        "observation_date" if "observation_date" in reader.fieldnames else reader.fieldnames[0]
    )
    val_col = SERIES_ID if SERIES_ID in reader.fieldnames else reader.fieldnames[-1]

    rows = [
        row
        for row in reader
        if row.get(date_col)
        and row.get(val_col)
        and row[val_col].strip() not in (".", "", "NaN", "None")
    ]
    if not rows:
        return {}

    rows.sort(key=lambda r: r[date_col])

    cutoff_str = (
        datetime.now(timezone.utc) - timedelta(days=int(lookback_days))
    ).strftime("%Y-%m-%d")
    recent_rows = [r for r in rows if r[date_col] >= cutoff_str] or rows

    series_points = [
        {
            "date": r[date_col].strip(),
            "value": round(float(r[val_col]), 4),
            "bps": round(float(r[val_col]) * 100.0, 2),
        }
        for r in recent_rows
    ]

    latest_pt = series_points[-1]
    start_pt = series_points[0]

    return {
        "series_id": SERIES_ID,
        "series_name": (
            "Moody's Seasoned Baa Corporate Bond Yield Relative to "
            "Yield on 10-Year Treasury Constant Maturity"
        ),
        "source_url": SERIES_PAGE_URL,
        "units": "Percent",
        "frequency": "Daily",
        "lookback_days": int(lookback_days),
        "start_date": start_pt["date"],
        "end_date": latest_pt["date"],
        "num_points": len(series_points),
        "latest": latest_pt,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeseries": series_points,
        "observations": [{"date": p["date"], "value": p["value"]} for p in series_points],
    }


def _find_existing_cache(out_path: Path, fallback_arg: str = "") -> Path | None:
    """Locate an existing baa10y_data.json cache if live fetch fails."""
    candidates: list[Path] = []
    if fallback_arg:
        candidates.append(Path(fallback_arg))
    candidates.append(out_path)

    here = Path(__file__).resolve().parent
    for base in (here, here.parent, here.parent.parent):
        candidates.append(base / "Parsed_Data" / "baa10y_data.json")
        candidates.append(base / "Source_Data" / "baa10y_data.json")
        candidates.append(base / "baa10y_data.json")

    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch BAA10Y 1-year time series from FRED.")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--fallback-file", type=str, default="")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip FRED request and read from an existing local JSON cache.",
    )
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else OUTPUT_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.offline:
        cache_path = _find_existing_cache(out_path, args.fallback_file)
        if cache_path is None:
            raise FileNotFoundError("Offline mode requested, but no existing baa10y_data.json found.")
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if out_path != cache_path:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Loaded offline cache from {cache_path} -> {out_path}")
    else:
        try:
            print(
                f"Fetching {SERIES_ID} ({args.lookback_days}-day window) from {SERIES_PAGE_URL}..."
            )
            csv_text = fetch_csv(lookback_days=args.lookback_days)
            payload = parse(csv_text, lookback_days=args.lookback_days)
            if not payload:
                raise RuntimeError("No valid BAA10Y observations returned from FRED.")
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved {payload['num_points']} points to {out_path}")
        except Exception as exc:
            cache_path = _find_existing_cache(out_path, args.fallback_file)
            if cache_path is not None:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                if out_path != cache_path:
                    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(f"Live FRED fetch failed ({exc}).")
                print(f"Fell back to local JSON cache: {cache_path}")
            else:
                raise

    latest = payload.get("latest") or (
        payload["timeseries"][-1] if payload.get("timeseries") else {}
    )
    print(
        f"Range: {payload.get('start_date', 'N/A')} -> {payload.get('end_date', 'N/A')} | "
        f"Latest ({latest.get('date', 'N/A')}): {latest.get('value', 'N/A')}% ({latest.get('bps', 'N/A')} bps)"
    )


if __name__ == "__main__":
    main()