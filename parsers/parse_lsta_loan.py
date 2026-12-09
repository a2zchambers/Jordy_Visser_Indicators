#!/usr/bin/env python3
"""
parse_lsta_loan.py — Parse Morningstar LSTA US Leveraged Loan Index
fact sheet PDF and save structured data to JSON.

Usage:
    python parse_lsta_loan.py
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import pdfplumber

# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# --- Paths ---
PDF_PATH = Path("/Users/adamlokhandwalla/Documents/A2Zchambers/Jordy Visser/download.pdf")
OUTPUT_FILE = PDF_PATH.parent / "lsta_loan_data.json"


def atomic_write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.rename(path)


def extract_text(path: Path) -> str:
    with pdfplumber.open(str(path)) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages)


# ============================================================
# 1. Index Details
# ============================================================

def parse_index_details(text: str) -> dict:
    data = {}

    m = re.search(r"Launch Date\s+([A-Za-z]{3}-\d{2}-\d{4})", text)
    if m:
        data["launch_date"] = m.group(1)

    m = re.search(r"Performance Start Date\s+([A-Za-z]{3}-\d{2}-\d{4})", text)
    if m:
        data["performance_start_date"] = m.group(1)

    m = re.search(r"Rebalance Frequency\s+(\w+)", text)
    if m:
        data["rebalance_frequency"] = m.group(1)

    m = re.search(r"Reconstitution Frequency\s+(\w+)", text)
    if m:
        data["reconstitution_frequency"] = m.group(1)

    m = re.search(r"Weighing Scheme\s+([^\n]+)", text)
    if m:
        data["weighing_scheme"] = m.group(1).strip()

    m = re.search(r"Morningstar ID\s+(F\w+)", text)
    if m:
        data["morningstar_id"] = m.group(1)

    m = re.search(r"Index Asset Class\s+([^\n]+)", text)
    if m:
        data["asset_class"] = m.group(1).strip()

    m = re.search(r"Base Currency\s+(US Dollar|Euros|British Pounds|Japanese Yen|Canadian Dollars|Australian Dollars|Swiss Francs|Swedish Kronor|New Zealand Dollars)", text)
    if m:
        data["base_currency"] = m.group(1)

    m = re.search(r"Return Type\s+([^\n]+)", text)
    if m:
        data["return_type"] = m.group(1).strip()

    m = re.search(r"Par Amount Outstanding \(mn\)\s+([\d,]+)", text)
    if m:
        data["par_amount_mn"] = float(m.group(1).replace(",", ""))

    m = re.search(r"Market Value \(mn\)\s+([\d,]+)", text)
    if m:
        data["market_value_mn"] = float(m.group(1).replace(",", ""))

    m = re.search(r"Data as of\s+([A-Za-z]+ \d{1,2}, \d{4})", text)
    if m:
        data["data_as_of"] = m.group(1)

    return data


# ============================================================
# 2. Annual Returns
# ============================================================

def parse_annual_returns(text: str) -> dict:
    data = {}

    m = re.search(r"((?:\d{4}\s+){9,}\d{4})\s+Index Rtn", text)
    if not m:
        m = re.search(r"((?:\d{4}\s+){9,}\d{4})", text)
    if not m:
        return data
    years = m.group(1).split()

    m = re.search(r"((?:-?[\d.]+\s+){10}-?[\d.]+)\s+Index Rtn %", text)
    if m:
        vals = m.group(1).split()
        data["index"] = dict(zip(years, [float(v) for v in vals]))

    m = re.search(r"((?:-?[\d.]+\s+){10}-?[\d.]+)\s+IR Index", text)
    if m:
        vals = m.group(1).split()
        data["ir_index"] = dict(zip(years, [float(v) for v in vals]))

    m = re.search(r"((?:-?[\d.]+\s+){10}-?[\d.]+)\s+PR Index", text)
    if m:
        vals = m.group(1).split()
        data["pr_index"] = dict(zip(years, [float(v) for v in vals]))

    return data


# ============================================================
# 3. Quarterly Returns (line-by-line token approach)
# ============================================================

def parse_quarterly_returns(text: str) -> dict:
    """Parse quarterly performance using line-by-line token extraction.
    
    For each line, extract all numeric tokens. If a line contains a year
    (2015-2030) followed by 4+ other numbers, treat the first 5 numbers
    after the year as q1, q2, q3, q4, total.
    """
    data = {}

    for line in text.split("\n"):
        # Find all numeric tokens (including negatives and dashes for missing)
        tokens = re.findall(r"(-?\d+\.?\d*|[—–-])", line)
        if len(tokens) < 6:
            continue

        # Find the year token (4-digit number in valid range)
        year_idx = None
        for i, tok in enumerate(tokens):
            if tok not in ("—", "-", "–") and tok.isdigit() and 2015 <= int(tok) <= 2030:
                year_idx = i
                break

        if year_idx is None:
            continue

        # Get the 5 tokens after the year
        after = tokens[year_idx + 1: year_idx + 6]
        if len(after) < 5:
            continue

        # Reject if all 5 are 4-digit years (header row)
        numeric_after = [v for v in after if v not in ("—", "-", "–")]
        if numeric_after and all(v.isdigit() and 2015 <= int(v) <= 2030 for v in numeric_after):
            continue

        # Convert to values
        vals = []
        for v in after:
            if v in ("—", "-", "–"):
                vals.append(None)
            else:
                try:
                    vals.append(float(v))
                except ValueError:
                    continue

        if len(vals) < 5:
            continue

        year = int(tokens[year_idx])
        data[str(year)] = {
            "q1": vals[0],
            "q2": vals[1],
            "q3": vals[2],
            "q4": vals[3],
            "total": vals[4],
        }

    return data


# ============================================================
# 4. Trailing Returns
# ============================================================

def parse_trailing_returns(text: str) -> dict:
    data = {}

    patterns = {
        "1_mo": r"1 Mo\s+(-?[\d.]+)",
        "3_mo": r"3 Mo\s+(-?[\d.]+)",
        "6_mo": r"6 Mo\s+(-?[\d.]+)",
        "1_yr": r"1 Yr\s+(-?[\d.]+)",
        "3_yr_ann": r"3 Yr Ann\s+(-?[\d.]+)",
        "5_yr_ann": r"5 Yr Ann\s+(-?[\d.]+)",
        "10_yr_ann": r"10 Yr Ann\s+(-?[\d.]+)",
        "since_inception_ann": r"Since Inception\s+(?:Annualized\s+)?(-?[\d.]+)",
    }

    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            data[key] = float(m.group(1))

    if "since_inception_ann" not in data:
        m = re.search(r"Since Inception.*?\n((?:-?[\d.]+\n)+)", text, re.DOTALL)
        if m:
            nums = re.findall(r"(-?[\d.]+)", m.group(1))
            if nums:
                data["since_inception_ann"] = float(nums[-1])

    return data


# ============================================================
# 5. Risk
# ============================================================

def parse_risk(text: str) -> dict:
    data = {}

    m = re.search(
        r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(-[\d.]+)\s+([A-Za-z]{3}-\d{2}-\d{4})\s*[–-]\s*([A-Za-z]{3}-\d{2}-\d{4})",
        text,
    )
    if m:
        data["std_dev_3y"] = float(m.group(1))
        data["std_dev_5y"] = float(m.group(2))
        data["std_dev_10y"] = float(m.group(3))
        data["sharpe_3y"] = float(m.group(4))
        data["sharpe_5y"] = float(m.group(5))
        data["sharpe_10y"] = float(m.group(6))
        data["max_drawdown_pct"] = float(m.group(7))
        data["max_drawdown_period"] = f"{m.group(8)}–{m.group(9)}"

    return data


# ============================================================
# 6. Index Statistics
# ============================================================

def parse_index_stats(text: str) -> dict:
    data = {}

    m = re.search(r"Yield \(%\)\s+([\d.]+)", text)
    if m:
        data["yield_pct"] = float(m.group(1))

    m = re.search(r"Average Bid Price\s+([\d.]+)", text)
    if m:
        data["avg_bid_price"] = float(m.group(1))

    m = re.search(r"Covenant Light \(%\)\s+([\d.]+)", text)
    if m:
        data["covenant_light_pct"] = float(m.group(1))

    m = re.search(r"Sponsored \(%\)\s+([\d.]+)", text)
    if m:
        data["sponsored_pct"] = float(m.group(1))

    m = re.search(r"Seniority - First Lien \(%\)\s+([\d.]+)", text)
    if m:
        data["first_lien_pct"] = float(m.group(1))

    m = re.search(r"Weighted Average Spread \(bps\)\s+([\d,]+)", text)
    if m:
        data["wtd_avg_spread_bps"] = float(m.group(1).replace(",", ""))

    return data


# ============================================================
# 7. Portfolio (sector, domicile, credit quality)
# ============================================================

def parse_portfolio(text: str) -> dict:
    data = {}

    # --- Credit Quality ---
    credit = {}
    for code in ["BBB", "BB", "CCC", "CC", "A", "B", "C", "D", "NR"]:
        m = re.search(rf"\b{code}\s+([\d.]+)\b(?![A-Z])", text)
        if m:
            credit[code] = float(m.group(1))
    if credit:
        data["credit_quality_pct"] = credit

        # --- Issuer Domicile ---
    country_codes = (
        "US|GB|CA|NL|IE|DE|FR|CH|ES|LU|MX|JP|AU|SG|HK|SE|NO|FI|DK|"
        "AT|BE|PT|IT|PL|CZ|IL|TW|KR|NZ|BR|AR|CL|CO|PE|ZA|NG|IN|ID|"
        "MY|PH|TH|VN|AE|SA|EG|TR|GR|HU|RO|SK|BG|HR|SI|LT|LV|EE|CY|MT|IS"
    )
    domicile = {}
    for m in re.finditer(rf"\b({country_codes})\s+([\d.]+)\b", text):
        domicile[m.group(1)] = float(m.group(2))
    if domicile:
        data["domicile_pct"] = domicile

    # --- Sector ---
    sector_patterns = [
        "Consumer Discretionary Distribution & Retail",
        "Health Care Equipment & Services",
        "Commercial & Professional Services",
        "Technology Hardware & Equipment",
        "Software & Services",
        "Food & Staples Retailing",
        "Hotels, Restaurants & Leisure",
        "Aerospace & Defense",
        "Capital Goods",
        "Consumer Services",
        "Financial Services",
        "Media & Entertainment",
        "Materials",
        "Insurance",
        "Industrials",
        "Energy",
        "Utilities",
        "Real Estate",
        "Telecom Services",
        "Diversified Banks",
        "Banks",
        "Semiconductors",
        "Internet Services",
        "Biotechnology",
        "Pharmaceuticals",
        "Beverages",
        "Food Products",
        "Airlines",
        "Transportation",
        "Construction & Engineering",
        "Chemicals",
        "Metals & Mining",
        "Paper & Forest Products",
        "Electric Utilities",
        "Gas Utilities",
        "Multi-Utilities",
        "Water Utilities",
        "Realty",
        "Engineering & Services",
    ]
    sector = {}
    for name in sector_patterns:
        escaped = re.escape(name)
        m = re.search(rf"(?<![A-Za-z&]){escaped}\s+([\d.]+)\b", text)
        if m:
            sector[name] = float(m.group(1))

    others_matches = re.findall(r"\bOthers\s+([\d.]+)\b", text)
    if others_matches:
        sector["Others"] = float(others_matches[-1])

    if sector:
        data["sector_pct"] = sector

    return data


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    logger.info(f"Parsing PDF: {PDF_PATH.name}")

    if not PDF_PATH.exists():
        logger.error(f"PDF not found: {PDF_PATH}")
        raise SystemExit(1)

    text = extract_text(PDF_PATH)

    if "LSTA" not in text and "Leveraged" not in text:
        logger.error("PDF doesn't look like LSTA data. Aborting.")
        raise SystemExit(1)

    results = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source": "download.pdf (Morningstar fact sheet)",
        "index_name": "Morningstar LSTA US Leveraged Loan TR USD",
    }

    sections = {
        "index_details": parse_index_details,
        "annual_returns_pct": parse_annual_returns,
        "quarterly_returns_pct": parse_quarterly_returns,
        "trailing_returns_pct": parse_trailing_returns,
        "risk": parse_risk,
        "index_stats": parse_index_stats,
        "portfolio": parse_portfolio,
    }

    for key, func in sections.items():
        data = func(text)
        if data:
            results[key] = data
            logger.info(f"  {key}: {len(data)} fields")
        else:
            logger.warning(f"  {key}: nothing found")

    atomic_write(OUTPUT_FILE, results)
    logger.info(f"\nSaved to {OUTPUT_FILE}")   