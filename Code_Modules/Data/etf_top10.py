"""
etf_top10.py — Phase 1: ETF Top-10 Universe Discovery & Inclusion Rationale.

Fetches top N holdings for target ETFs via yfinance, attaches ETF catalog metadata
(category, fund name, expense ratio, AUM), generates plain-English inclusion
rationales, deduplicates constituents into `unique_tickers`, and persists results
to `Parsed_Data/etf_top10.json`.

Setup & Troubleshooting:
  1. Install / upgrade dependencies in your active Python environment:
       pip3 install --upgrade yfinance pandas
       # or if inside a virtual environment:
       pip install --upgrade yfinance pandas
  2. Run from project root or Code_Modules/Data:
       python3 Code_Modules/Data/etf_top10.py
       # or inside Code_Modules/Data/:
       python3 etf_top10.py
  3. Troubleshooting:
       - Use `python3` on macOS `zsh` if `python` is not aliased.
       - If `funds_data.top_holdings` returns empty for a ticker, verify the ticker
         symbol and ensure `yfinance` is up to date.
       - If `config.py` is not on `sys.path`, falls back automatically to
         `<repo_root>/Parsed_Data/etf_top10.json`.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yfinance as yf

DEFAULT_TOP_N: int = 10

# Structured ETF Catalog from user list:
# (ticker, category, fund_name, expense_ratio_pct, aum_label)
ETF_CATALOG: list[tuple[str, str, str, float, str]] = [
    # Broad Market
    ("SPY", "Broad Market", "SPDR S&P 500 ETF", 0.09, "~$600B+"),
    ("QQQ", "Broad Market", "Invesco QQQ (Nasdaq-100)", 0.20, "~$300B+"),
    ("VTI", "Broad Market", "Vanguard Total Stock Market", 0.03, "~$700B+"),
    ("IVV", "Broad Market", "iShares Core S&P 500", 0.03, "~$500B+"),
    ("VWO", "Broad Market", "Vanguard FTSE Developed Markets", 0.14, "~$200B+"),
    # Energy
    ("XLE", "Energy", "Energy Select Sector SPDR", 0.08, "$40B"),
    ("VDE", "Energy", "Vanguard Energy", 0.09, "$12B"),
    ("IYE", "Energy", "iShares U.S. Energy", 0.37, "$2B"),
    ("FENY", "Energy", "Fidelity MSCI Energy", 0.08, "$2B"),
    ("XOP", "Energy", "SPDR S&P Oil & Gas E&P", 0.35, "$8B"),
    ("USO", "Energy", "United States Oil Fund", 0.68, "$10B+"),
    ("IXC", "Energy", "iShares Global Energy", 0.39, "$2B"),
    ("MLPX", "Energy", "Global X MLP & Energy Infra", 0.68, "$3B"),
    ("TAN", "Energy", "Invesco Solar", 0.65, "$1B+"),
    ("PBW", "Energy", "Invesco WilderHill Clean Energy", 0.65, "$1B+"),
    ("OIH", "Energy", "VanEck Oil Services", 0.35, "$2B"),
    # Financials
    ("XLF", "Financials", "Financial Select Sector SPDR", 0.08, "$51B"),
    ("VFH", "Financials", "Vanguard Financials", 0.09, "$15B"),
    ("IYF", "Financials", "iShares U.S. Financials", 0.37, "$10B"),
    ("FNH", "Financials", "Fidelity MSCI Financials", 0.08, "$5B"),
    ("KRE", "Financials", "SPDR S&P Regional Banking", 0.35, "$3B"),
    ("KBE", "Financials", "SPDR S&P Bank", 0.35, "$3B"),
    ("XHB", "Financials", "SPDR S&P Homebuilders", 0.35, "$2B"),
    # Technology
    ("XLK", "Technology", "Technology Select Sector SPDR", 0.08, "$108B"),
    ("VGT", "Technology", "Vanguard Information Technology", 0.09, "$150B"),
    ("IYW", "Technology", "iShares U.S. Technology", 0.37, "$23B"),
    ("FTEC", "Technology", "Fidelity MSCI Information Tech", 0.08, "$21B"),
    ("SMH", "Technology", "VanEck Semiconductor", 0.35, "$75B"),
    ("SOXX", "Technology", "iShares Semiconductor", 0.35, "$30B"),
    ("IGM", "Technology", "iShares Expanded Tech Sector", 0.37, "$11B"),
    ("BUG", "Technology", "Global X Cybersecurity", 0.50, "$5B"),
    ("HACK", "Technology", "Amplify Cybersecurity", 0.68, "$3B"),
    ("QQQM", "Technology", "Invesco Nasdaq-100", 0.15, "$40B+"),
    # Real Estate
    ("XLRE", "Real Estate", "Real Estate Select Sector SPDR", 0.08, "$8B"),
    ("VNQ", "Real Estate", "Vanguard Real Estate", 0.13, "$66B"),
    ("SCHH", "Real Estate", "Schwab U.S. REIT", 0.07, "$11B"),
    ("IYR", "Real Estate", "iShares U.S. Real Estate", 0.37, "$4B"),
    ("USRT", "Real Estate", "iShares Core U.S. REIT", 0.10, "$3B"),
    ("FREL", "Real Estate", "Fidelity MSCI Real Estate", 0.08, "$1.4B"),
    ("REM", "Real Estate", "iShares Mortgage Real Estate", 0.48, "$450M"),
    ("MORT", "Real Estate", "VanEck Mortgage REIT Income", 0.43, "$325M"),
    # Other Sectors — Health Care
    ("XLV", "Health Care", "Health Care Select Sector SPDR", 0.08, "$60B"),
    ("VHT", "Health Care", "Vanguard Health Care", 0.09, "$40B"),
    ("IYH", "Health Care", "iShares U.S. Healthcare", 0.37, "$12B"),
    # Other Sectors — Consumer Discretionary
    ("XLY", "Consumer Discretionary", "Consumer Discretionary SPDR", 0.08, "$45B"),
    ("VXF", "Consumer Discretionary", "Vanguard Consumer Discretionary", 0.09, "$15B"),
    ("IXC", "Consumer Discretionary", "iShares U.S. Consumer Discretionary", 0.37, "$8B"),
    # Other Sectors — Consumer Staples
    ("XLP", "Consumer Staples", "Consumer Staples SPDR", 0.08, "$25B"),
    ("VLP", "Consumer Staples", "Vanguard Consumer Staples", 0.09, "$15B"),
    ("IXP", "Consumer Staples", "iShares U.S. Consumer Staples", 0.37, "$10B"),
    # Other Sectors — Communication Services
    ("XLC", "Communication Services", "Communication Services SPDR", 0.08, "$35B"),
    ("VXC", "Communication Services", "Vanguard Communication Services", 0.09, "$10B"),
    ("IYW", "Communication Services", "iShares U.S. Telecom", 0.37, "$5B"),
    # Other Sectors — Industrials
    ("XLI", "Industrials", "Industrial Select Sector SPDR", 0.08, "$35B"),
    ("VIZ", "Industrials", "Vanguard Industrials", 0.09, "$15B"),
    ("IYJ", "Industrials", "iShares U.S. Industrials", 0.37, "$10B"),
    # Other Sectors — Materials
    ("XLB", "Materials", "Materials Select Sector SPDR", 0.08, "$20B"),
    ("VNR", "Materials", "Vanguard Materials", 0.09, "$10B"),
    ("IYN", "Materials", "iShares U.S. Materials", 0.37, "$5B"),
    # Other Sectors — Utilities
    ("XLU", "Utilities", "Utilities Select Sector SPDR", 0.08, "$20B"),
    ("VPU", "Utilities", "Vanguard Utilities", 0.09, "$10B"),
    ("IDU", "Utilities", "iShares U.S. Utilities", 0.37, "$5B"),
]

ETF_CATALOG_BY_TICKER: dict[str, dict[str, Any]] = {}
for _tkr, _cat, _fname, _er, _aum in ETF_CATALOG:
    if _tkr not in ETF_CATALOG_BY_TICKER:
        ETF_CATALOG_BY_TICKER[_tkr] = {
            "etf": _tkr,
            "category": _cat,
            "catalog_fund_name": _fname,
            "expense_ratio_pct": _er,
            "aum_label": _aum,
        }

DEFAULT_ETFS: list[str] = list(ETF_CATALOG_BY_TICKER.keys())


def _resolve_project_root() -> Path:
    """Resolve repository root whether file lives in project root or Code_Modules/Data/."""
    try:
        here = Path(__file__).resolve()
    except NameError:
        return Path.cwd()

    if here.parent.name == "Data" and here.parent.parent.name == "Code_Modules":
        return here.parent.parent.parent
    if here.parent.name == "Code_Modules":
        return here.parent.parent
    return here.parent


def _resolve_default_output_path() -> Path:
    """Resolve Parsed_Data/etf_top10.json using project config when available."""
    root_dir = _resolve_project_root()
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    try:
        import config  # type: ignore

        parsed_cfg = getattr(config, "Parsed_Data", None)
        parsed_dir = Path(getattr(parsed_cfg, "DIR", root_dir / "Parsed_Data"))
    except Exception:
        parsed_dir = root_dir / "Parsed_Data"

    return parsed_dir / "etf_top10.json"


def classify_etf_methodology(
    etf_info: dict[str, Any],
    catalog_meta: dict[str, Any] | None = None,
) -> str:
    """Classify ETF weighting/selection style from metadata and catalog context."""
    summary = (etf_info.get("longBusinessSummary") or "").lower()
    name = (etf_info.get("longName") or etf_info.get("shortName") or "").lower()
    cat_name = ((catalog_meta or {}).get("catalog_fund_name") or "").lower()
    combined = f"{name} {cat_name} {summary}"

    if "equal weight" in combined or "equal-weight" in combined:
        return "equal_weight"
    if "dividend" in combined or "yield" in combined or "income" in combined:
        return "dividend_screened"
    if (
        "market-cap" in combined
        or "market capitalization" in combined
        or "cap-weighted" in combined
        or "select sector" in combined
        or "msci" in combined
        or "total stock market" in combined
        or "s&p 500" in combined
        or "nasdaq-100" in combined
    ):
        return "cap_weighted"
    return "index_weighted"


def _format_market_cap(market_cap: Any) -> str:
    """Format raw market capitalization into a concise human-readable label."""
    if isinstance(market_cap, (int, float)) and market_cap > 0:
        if market_cap >= 1e12:
            return f"${market_cap / 1e12:.2f}T mega-cap"
        if market_cap >= 1e9:
            return f"${market_cap / 1e9:.0f}B large-cap"
        if market_cap >= 1e6:
            return f"${market_cap / 1e6:.0f}M mid-cap"
    return ""


def _normalize_weight_pct(raw_weight: Any) -> float:
    """Normalize holding weight into percentage points (e.g., 0.072 -> 7.20)."""
    try:
        val = float(raw_weight)
    except (TypeError, ValueError):
        return 0.0
    if pd.isna(val):
        return 0.0
    return val * 100.0 if 0.0 <= val <= 1.0 else val


def build_inclusion_reason(
    etf_ticker: str,
    methodology: str,
    rank: int,
    weight_pct: float,
    stock_info: dict[str, Any],
) -> str:
    """Generate a plain-English reason why a constituent holds a top-N slot."""
    sector = stock_info.get("sector") or "Broad Market"
    industry = stock_info.get("industry") or ""
    cap_str = _format_market_cap(stock_info.get("marketCap"))
    div_yield = stock_info.get("dividendYield")

    parts: list[str] = []

    if methodology == "cap_weighted":
        cap_note = f" ({cap_str})" if cap_str else ""
        parts.append(
            f"Ranked #{rank} ({weight_pct:.2f}%) because {etf_ticker} weights by market cap,"
            f" giving larger businesses{cap_note} higher index representation."
        )
    elif methodology == "dividend_screened":
        yld_note = (
            f" (~{float(div_yield) * 100:.2f}% yield)"
            if isinstance(div_yield, (int, float)) and div_yield > 0
            else ""
        )
        parts.append(
            f"Ranked #{rank} ({weight_pct:.2f}%) based on dividend/income profile{yld_note}"
            f" and size/eligibility screens under {etf_ticker}'s strategy."
        )
    elif methodology == "equal_weight":
        parts.append(
            f"Ranked #{rank} ({weight_pct:.2f}%) within an equal-weight / periodic"
            f" rebalance structure rather than pure market-cap concentration."
        )
    else:
        cap_note = f" as a {cap_str}" if cap_str else ""
        parts.append(
            f"Ranked #{rank} ({weight_pct:.2f}%) as a core constituent{cap_note}"
            f" aligned with {etf_ticker}'s benchmark methodology."
        )

    if industry:
        parts.append(f"Primary {sector} ({industry}) exposure.")
    else:
        parts.append(f"Primary {sector} exposure.")

    return " ".join(parts)


def fetch_single_etf_top10(
    etf_ticker: str,
    top_n: int = DEFAULT_TOP_N,
    pause_sec: float = 0.08,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch top N holdings and metadata for one ETF."""
    tkr = etf_ticker.strip().upper()
    if not tkr:
        raise ValueError("Empty ETF ticker provided.")

    cat_meta = ETF_CATALOG_BY_TICKER.get(tkr, {})
    category = cat_meta.get("category") or "Other"
    expense_ratio_pct = cat_meta.get("expense_ratio_pct")
    aum_label = cat_meta.get("aum_label") or "N/A"

    etf = yf.Ticker(tkr)
    try:
        etf_info = etf.info or {}
    except Exception:
        etf_info = {}

    etf_name = (
        cat_meta.get("catalog_fund_name")
        or etf_info.get("longName")
        or etf_info.get("shortName")
        or tkr
    )
    methodology = classify_etf_methodology(etf_info, catalog_meta=cat_meta)

    funds_data = getattr(etf, "funds_data", None)
    holdings_df = getattr(funds_data, "top_holdings", None)
    if holdings_df is None or not isinstance(holdings_df, pd.DataFrame) or holdings_df.empty:
        raise ValueError(f"No top_holdings returned for {tkr}.")

    sliced = holdings_df.head(top_n).copy()
    records: list[dict[str, Any]] = []

    for rank, (symbol, rec) in enumerate(sliced.iterrows(), start=1):
        sym = str(symbol).strip().upper()
        company = rec.get("Name") or sym
        weight_pct = _normalize_weight_pct(rec.get("Holding Percent", 0.0))

        try:
            stock_info = yf.Ticker(sym).info or {}
        except Exception:
            stock_info = {}

        sector = stock_info.get("sector") or "N/A"
        industry = stock_info.get("industry") or "N/A"
        market_cap = stock_info.get("marketCap")
        market_cap_clean = (
            float(market_cap) if isinstance(market_cap, (int, float)) and market_cap > 0 else None
        )

        reason = build_inclusion_reason(
            etf_ticker=tkr,
            methodology=methodology,
            rank=rank,
            weight_pct=weight_pct,
            stock_info=stock_info,
        )

        records.append(
            {
                "etf": tkr,
                "category": category,
                "etf_name": etf_name,
                "expense_ratio_pct": expense_ratio_pct,
                "aum_label": aum_label,
                "methodology": methodology,
                "rank": rank,
                "ticker": sym,
                "company": company,
                "weight_pct": round(weight_pct, 2),
                "sector": sector,
                "industry": industry,
                "market_cap": market_cap_clean,
                "reason": reason,
            }
        )

        if pause_sec > 0:
            time.sleep(pause_sec)

    etf_meta = {
        "etf": tkr,
        "category": category,
        "etf_name": etf_name,
        "expense_ratio_pct": expense_ratio_pct,
        "aum_label": aum_label,
        "methodology": methodology,
        "holdings_count": len(records),
        "top_n_weight_sum_pct": round(sum(r["weight_pct"] for r in records), 2),
    }
    return records, etf_meta


def build_etf_top10_payload(
    etf_tickers: Iterable[str] = DEFAULT_ETFS,
    top_n: int = DEFAULT_TOP_N,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run top-10 analysis across ETFs, deduplicate tickers, and optionally write JSON."""
    clean_tickers: list[str] = []
    for raw in etf_tickers:
        sym = str(raw).strip().upper()
        if sym and sym not in clean_tickers:
            clean_tickers.append(sym)

    all_rows: list[dict[str, Any]] = []
    etf_summaries: dict[str, Any] = {}
    warnings: list[str] = []

    for tkr in clean_tickers:
        try:
            rows, meta = fetch_single_etf_top10(tkr, top_n=top_n)
            all_rows.extend(rows)
            etf_summaries[tkr] = meta
        except Exception as exc:
            warnings.append(f"{tkr}: {exc}")

    unique_tickers: list[str] = []
    for r in all_rows:
        sym = r["ticker"]
        if sym not in unique_tickers:
            unique_tickers.append(sym)

    payload: dict[str, Any] = {
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_n": top_n,
        "etfs_requested": clean_tickers,
        "etfs_loaded": list(etf_summaries.keys()),
        "etf_summaries": etf_summaries,
        "unique_tickers": unique_tickers,
        "unique_ticker_count": len(unique_tickers),
        "warnings": warnings,
        "rows": all_rows,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def payload_to_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert a Phase 1 payload dict into a clean display DataFrame."""
    rows = payload.get("rows") or []
    cols = [
        "ETF",
        "Category",
        "Rank",
        "Ticker",
        "Company",
        "Weight (%)",
        "ER (%)",
        "AUM",
        "Sector",
        "Industry",
        "Reason",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows).rename(
        columns={
            "etf": "ETF",
            "category": "Category",
            "rank": "Rank",
            "ticker": "Ticker",
            "company": "Company",
            "weight_pct": "Weight (%)",
            "expense_ratio_pct": "ER (%)",
            "aum_label": "AUM",
            "sector": "Sector",
            "industry": "Industry",
            "reason": "Reason",
        }
    )
    return df[[c for c in cols if c in df.columns]]


def get_etf_top10_universe(
    etf_tickers: Iterable[str] = DEFAULT_ETFS,
    top_n: int = DEFAULT_TOP_N,
    save_json: bool = True,
    output_path: Path | str | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """
    Convenience entry point for `app.py` and downstream modules.

    Returns:
        `(df, unique_tickers, payload)`
    """
    target_path = (
        Path(output_path)
        if output_path is not None
        else (_resolve_default_output_path() if save_json else None)
    )
    payload = build_etf_top10_payload(
        etf_tickers=etf_tickers,
        top_n=top_n,
        output_path=target_path,
    )
    df = payload_to_dataframe(payload)
    unique_tickers = list(payload.get("unique_tickers") or [])
    return df, unique_tickers, payload


if __name__ == "__main__":
    out_path = _resolve_default_output_path()
    print(f"Running Phase 1 ETF Top-10 discovery for {len(DEFAULT_ETFS)} catalog ETFs...")
    df_out, uniq_out, full_payload = get_etf_top10_universe(
        etf_tickers=DEFAULT_ETFS,
        top_n=DEFAULT_TOP_N,
        save_json=True,
        output_path=out_path,
    )

    for warn in full_payload.get("warnings", []):
        print(f"[Warning] {warn}")

    if not df_out.empty:
        print(
            df_out[["ETF", "Category", "Rank", "Ticker", "Weight (%)", "Reason"]].to_string(
                index=False
            )
        )

    print(f"\nLoaded ETFs: {len(full_payload.get('etfs_loaded', []))}/{len(DEFAULT_ETFS)}")
    print(f"Deduplicated tickers ({len(uniq_out)}): {uniq_out}")
    print(f"Saved JSON snapshot to: {out_path}")