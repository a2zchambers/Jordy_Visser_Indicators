#!/usr/bin/env python3
"""
parse_empsit.py — Parse key labor market metrics from the BLS
Employment Situation news release and save to JSON.

Usage:
    python parse_empsit.py
"""

import json
import re
from pathlib import Path

from curl_cffi import requests as cffi_requests

URL = "https://www.bls.gov/news.release/empsit.nr0.htm"
OUTPUT_FILE = Path(__file__).parent / "empsit_data.json"


def fetch_text(url: str) -> str:
    """Fetch the page and return plain text (HTML tags stripped)."""
    resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
    resp.raise_for_status()
    text = re.sub(r"<[^>]+>", " ", resp.text)
    return re.sub(r"\s+", " ", text)


def parse(text: str) -> dict:
    """Extract key metrics from the plain-text release."""
    data = {}

    m = re.search(
        r"unemployment rate\s*(?:was\s+\w+\s+at|changed\s+(?:little\s+)?(?:at|to)|held\s+at|at|,?\s*at)\s+([\d.]+)\s+percent",
        text,
    )
    if not m:
        m = re.search(r"unemployment rate\s*\(([\d.]+)\s+percent\)", text)
    if m:
        data["unemployment_rate_pct"] = float(m.group(1))

    m = re.search(
        r"number of unemployed (?:people|persons)\s*(?:,?\s*at|changed\s+(?:little\s+)?(?:at|to))\s+([\d.]+)\s+million",
        text,
    )
    if m:
        data["unemployed_millions"] = float(m.group(1))

    m = re.search(
        r"nonfarm payroll employment\s+(?:rose|increased|fell|declined)\s+by\s+([\d,]+)",
        text,
    )
    if m:
        data["payroll_change"] = int(m.group(1).replace(",", ""))
    else:
        m = re.search(
            r"nonfarm payroll employment\s*(?:changed\s+(?:little\s+)?\S+\s*\(?\+?([\d,]+)\)?|(\+?[\-]?[\d,]+)\)",
            text,
        )
        if m:
            val = m.group(1) or m.group(2)
            data["payroll_change"] = int(val.replace(",", ""))

    m = re.search(
        r"labor force participation rate\s*(?:,?\s*at|was\s+\w+\s+at|held\s+at)\s+([\d.]+)\s+percent",
        text,
    )
    if m:
        data["labor_force_participation_pct"] = float(m.group(1))

    m = re.search(
        r"employment-population ratio\s*(?:,?\s*at|was\s+\w+\s+at|held\s+at)\s+([\d.]+)\s+percent",
        text,
    )
    if m:
        data["emp_pop_ratio_pct"] = float(m.group(1))

    m = re.search(r"long-term unemployed.*?at\s+([\d.]+)\s+million", text)
    if m:
        data["long_term_unemployed_millions"] = float(m.group(1))

    m = re.search(
        r"part[- ]time for economic reasons.*?(?:to|at)\s+([\d.]+)\s+million",
        text,
    )
    if m:
        data["part_time_economic_millions"] = float(m.group(1))

    m = re.search(
        r"marginally attached to the labor force.*?at\s+([\d.]+)\s+million",
        text,
    )
    if m:
        data["marginally_attached_millions"] = float(m.group(1))

    m = re.search(r"discouraged workers.*?at\s+([\d,]+),?000", text)
    if m:
        data["discouraged_workers_thousands"] = int(m.group(1).replace(",", ""))

    return data


if __name__ == "__main__":
    print("Fetching BLS Employment Situation release...")
    text = fetch_text(URL)
    results = parse(text)

    if not results:
        print("No data extracted – page structure may have changed.")
    else:
        OUTPUT_FILE.write_text(json.dumps(results, indent=2))
        print(f"Saved to {OUTPUT_FILE}")   