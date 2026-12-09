#!/usr/bin/env python3
"""
sp500_margin.py — S&P 500 Aggregate TTM Net Profit Margin (4-quarter trend)
Source: SEC EDGAR (free, no API key)
Run:    python3 sp500_margin.py
Output: sp500_margin.json (read by app.py)

First run: ~10 minutes (503 companies × 2 requests)
Subsequent runs: instant (uses checkpoint.json cache)
Re-run: once per quarter when new 10-Qs drop
"""

import io
import json
import time
import pandas as pd
import requests
from datetime import datetime

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
HEADERS = {"User-Agent": "VisserTree adam@example.com"}
BATCH_SIZE = 50
RATE_LIMIT_SLEEP = 0.11
CHECKPOINT_FILE = "checkpoint.json"
OUTPUT_FILE = "sp500_margin.json"

# ──────────────────────────────────────────────
# STEP 1: Get S&P 500 tickers
# ──────────────────────────────────────────────

def get_tickers_wikipedia():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    print("Step 1: Fetching from Wikipedia…")
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    tables = pd.read_html(io.StringIO(r.text))
    for table in tables:
        if "Symbol" in table.columns:
            return table["Symbol"].str.strip().str.upper().tolist()
    raise ValueError("No 'Symbol' column found")


def get_tickers_yfiua():
    url = "https://yfiua.github.io/index-constituents/constituents-sp500.csv"
    print("Step 1 (fallback): yfiua…")
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return df["Symbol"].str.strip().str.upper().tolist()


# ──────────────────────────────────────────────
# STEP 2: Ticker → CIK
# ──────────────────────────────────────────────

def build_ticker_to_cik():
    url = "https://www.sec.gov/files/company_tickers.json"
    print("Step 2: Fetching SEC ticker map…")
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    return {v["ticker"].upper(): v["cik_str"] for v in data.values()}


# ──────────────────────────────────────────────
# STEP 3: Fetch TTM series (4 quarters) per company
# ──────────────────────────────────────────────

def get_ttm_series(concept, cik, n=4):
    """Return last n TTM values (one per quarter-end, oldest → newest)."""
    url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code == 404:
        return []
    facts = r.json().get("units", {}).get("USD", [])
    if not facts:
        return []
    quarters = sorted(
        [f for f in facts if (f.get("fp") or "").startswith("Q")],
        key=lambda x: x["end"]
    )
    if len(quarters) < 4:
        return []
    ttm_values = []
    for i in range(len(quarters) - n, len(quarters)):
        window = quarters[max(0, i - 3):i + 1]
        if len(window) == 4:
            ttm_values.append(sum(f["val"] for f in window))
    return ttm_values


def fetch_company(cik):
    """Return (ni_series, rev_series) — each a list of up to 4 TTM values."""
    ni_series = get_ttm_series("NetIncomeLoss", cik, n=4)
    time.sleep(RATE_LIMIT_SLEEP)
    rev_series = get_ttm_series(
        "RevenueFromContractWithCustomerExcludingAssessedTax", cik, n=4
    )
    if not rev_series:
        time.sleep(RATE_LIMIT_SLEEP)
        rev_series = get_ttm_series("Revenues", cik, n=4)
    return ni_series, rev_series


def load_checkpoint():
    try:
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_checkpoint(results):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(results, f)


# ──────────────────────────────────────────────
# STEP 4: Aggregate trend + signal
# ──────────────────────────────────────────────

def aggregate_trend(results):
    """Compute aggregate margin for each of the last 4 quarter-ends."""
    margins = []
    for i in range(4):
        total_ni = sum(
            v["ni"][i] for v in results.values()
            if v.get("ni") and len(v["ni"]) > i
        )
        total_rev = sum(
            v["rev"][i] for v in results.values()
            if v.get("rev") and len(v["rev"]) > i
        )
        if total_rev:
            margins.append(total_ni / total_rev * 100)
        else:
            margins.append(None)
    return margins


def compute_signal(margins):
    """Determine signal from the 4-quarter trend."""
    valid = [m for m in margins if m is not None]
    if len(valid) < 2:
        return "INSUFFICIENT DATA", 0

    consecutive_declining = 0
    for i in range(len(valid) - 1, 0, -1):
        if valid[i] < valid[i - 1]:
            consecutive_declining += 1
        else:
            break

    if consecutive_declining >= 3:
        signal = "RED (declining 3+ qtrs)"
    elif consecutive_declining >= 1:
        signal = "YELLOW (declining)"
    elif valid[-1] > valid[0]:
        signal = "RISING"
    else:
        signal = "FLAT"

    return signal, consecutive_declining


def get_quarter_labels(results):
    """Derive quarter labels from the most recent filing end-date."""
    latest_end = ""
    for v in results.values():
        if v.get("ni") and len(v["ni"]) > 0:
            # We don't store end dates in results, so use a heuristic:
            # the most recent quarter based on today's date
            pass
    # Simpler: use current date to determine the latest reported quarter
    now = datetime.now()
    y, m = now.year, now.month
    # 10-Qs are filed ~40 days after quarter end
    # So in Nov, Q3 is the latest fully reported
    if m <= 4:
        q, y = 4, y - 1
    elif m <= 7:
        q, y = 1, y
    elif m <= 10:
        q, y = 2, y
    else:
        q, y = 3, y

    labels = []
    for i in range(3, -1, -1):
        qq = q - i
        yy = y
        while qq < 1:
            qq += 4
            yy -= 1
        labels.append(f"{yy}-Q{qq}")
    return labels


def get_next_update(results):
    """Estimate when the next 10-Qs will refresh this data."""
    now = datetime.now()
    y, m = now.year, now.month
    if m <= 4:
        q, y = 4, y - 1
    elif m <= 7:
        q, y = 1, y
    elif m <= 10:
        q, y = 2, y
    else:
        q, y = 3, y

    next_q = q + 1
    next_y = y
    if next_q > 4:
        next_q = 1
        next_y += 1
    q_end_month = {1: 3, 2: 6, 3: 9, 4: 12}[next_q]
    return f"{next_y}-{q_end_month:02d}-30"


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    # Step 1
    try:
        tickers = get_tickers_wikipedia()
        source = "Wikipedia"
    except Exception as e:
        print(f"  Wikipedia failed ({e}), trying yfiua…")
        tickers = get_tickers_yfiua()
        source = "yfiua"
    tickers = sorted(set(tickers))
    print(f"  {len(tickers)} tickers (source: {source})")

    # Step 2
    sec_map = build_ticker_to_cik()
    pairs = []
    missing = []
    for t in tickers:
        cik = sec_map.get(t) or sec_map.get(t.replace(".", "-"))
        if cik is not None:
            pairs.append((t, cik))
        else:
            missing.append(t)
    print(f"  {len(pairs)} matched to CIK")
    if missing:
        print(f"  ⚠ {len(missing)} not found: {missing[:10]}...")

    # Step 3 (batched with checkpoint)
    results = load_checkpoint()
    if results:
        print(f"  Resuming: {len(results)} already cached")

    total_batches = (len(pairs) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"\nStep 3: Fetching TTM financials ({total_batches} batches of {BATCH_SIZE})…\n")

    for batch_num in range(1, total_batches + 1):
        batch = pairs[(batch_num - 1) * BATCH_SIZE : batch_num * BATCH_SIZE]

        for ticker, cik in batch:
            if ticker in results:
                continue
            try:
                ni, rev = fetch_company(cik)
            except Exception as e:
                print(f"  ⚠ {ticker}: {e}")
                ni, rev = [], []
            results[ticker] = {"cik": cik, "ni": ni, "rev": rev}

        save_checkpoint(results)
        done = sum(1 for v in results.values() if v.get("ni") and v.get("rev"))
        print(f"  Batch {batch_num}/{total_batches} done ({done} ok so far)")
        time.sleep(1)

    # Step 4: Aggregate + signal
    margins = aggregate_trend(results)
    signal, consecutive_declining = compute_signal(margins)
    quarters = get_quarter_labels(results)
    next_update = get_next_update(results)

    n_ok = sum(1 for v in results.values() if v.get("ni") and v.get("rev"))
    n_skip = len(results) - n_ok

    current_ni = sum(
        v["ni"][-1] for v in results.values()
        if v.get("ni") and len(v["ni"]) > 0
    )
    current_rev = sum(
        v["rev"][-1] for v in results.values()
        if v.get("rev") and len(v["rev"]) > 0
    )

    # Additional fields
    valid_margins = [m for m in margins if m is not None]
    yoy_change = (
        round(valid_margins[-1] - valid_margins[0], 2)
        if len(valid_margins) >= 2
        else 0
    )
    stretched = (
        margins[-1] is not None and margins[-1] > 20.0
        if margins
        else False
    )

    # Save JSON
    output = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "aggregate_margin_pct": round(margins[-1], 2) if margins and margins[-1] else None,
        "trend_pct": [round(m, 2) if m else None for m in margins],
        "quarters": quarters,
        "yoy_change_pct": yoy_change,
        "consecutive_declining": consecutive_declining,
        "signal": signal,
        "stretched": stretched,
        "aggregate_ttm_ni_trillions": round(current_ni / 1e12, 2),
        "aggregate_ttm_rev_trillions": round(current_rev / 1e12, 2),
        "companies_included": n_ok,
        "companies_skipped": n_skip,
        "next_update": next_update,
        "computed_at": datetime.now().isoformat(),
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary
    print(f"\n{'=' * 50}")
    print(f"  S&P 500 Aggregate TTM Net Profit Margin")
    print(f"{'=' * 50}")
    if margins and margins[-1]:
        print(f"  Current:           {margins[-1]:.2f}%")
    else:
        print(f"  Current:           N/A")
    print(f"  Quarters:          {quarters}")
    print(f"  Trend:             {[f'{m:.1f}%' if m else '—' for m in margins]}")
    print(f"  YoY Change:        {yoy_change:+.2f}pp")
    print(f"  Consecutive ↓:     {consecutive_declining}")
    print(f"  Signal:            {signal}")
    print(f"  Stretched (>20%):  {'⚠️ YES' if stretched else 'No'}")
    print(f"  Aggregate TTM NI:  ${current_ni / 1e12:.2f}T")
    print(f"  Aggregate TTM Rev: ${current_rev / 1e12:.2f}T")
    print(f"  Companies:         {n_ok} ok / {n_skip} skipped")
    print(f"  Next Update:       {next_update}")
    print(f"  Saved to:          {OUTPUT_FILE}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()   