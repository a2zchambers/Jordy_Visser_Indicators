"""
sp500_profit_margins.py — Quarterly S&P 500 Operating & Net Profit Margins (~503 Tickers).

Fetches the full S&P 500 constituent ticker list (~503 stocks), pulls quarterly
income statement metrics via `yfinance` to compute quarterly aggregate operating
and net profit margins as well as per-ticker margin snapshots, and saves the
complete result to `Parsed_Data/sp500_margin.json`.

Setup & Troubleshooting:
  1. Ensure dependencies are installed:
       pip3 install --upgrade yfinance pandas numpy requests lxml beautifulsoup4
  2. Run from project root or Code_Modules/Data:
       python3 Code_Modules/Data/sp500_profit_margins.py
       # or inside Code_Modules/Data/:
       python3 sp500_profit_margins.py
       # quick smoke test with fewer tickers:
       python3 Code_Modules/Data/sp500_profit_margins.py --max-tickers 25 --pause-sec 0.02
  3. Troubleshooting:
       - Pulling ~503 tickers via `yfinance` takes several minutes; adjust
         `--pause-sec` or pass `--max-tickers` when smoke-testing.
       - If Wikipedia constituent lookup is blocked/offline, place a CSV with a
         `Symbol` or `Ticker` column in `Source_Data/` or `Parsed_Data/`.
       - If a run yields zero valid quarters and an existing `sp500_margin.json`
         is already present, the script preserves the existing file on disk
         instead of overwriting it with empty data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests
import yfinance as yf

WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

FALLBACK_SP500_TICKERS: list[str] = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "GOOG",
    "META",
    "BRK-B",
    "JPM",
    "XOM",
    "UNH",
    "LLY",
    "V",
    "PG",
    "HD",
    "COST",
    "MA",
    "AVGO",
    "JNJ",
    "WMT",
]


def _resolve_project_root() -> Path:
    try:
        here = Path(__file__).resolve()
    except NameError:
        return Path.cwd()

    if here.parent.name == "Data" and here.parent.parent.name == "Code_Modules":
        return here.parent.parent.parent
    if here.parent.name == "Code_Modules":
        return here.parent.parent
    return here.parent


def _resolve_dirs() -> tuple[Path, Path, Path]:
    root_dir = _resolve_project_root()
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    try:
        import config  # type: ignore

        parsed_dir = Path(
            getattr(getattr(config, "Parsed_Data", None), "DIR", root_dir / "Parsed_Data")
        )
        source_dir = Path(
            getattr(getattr(config, "Source_Data", None), "DIR", root_dir / "Source_Data")
        )
    except Exception:
        parsed_dir = root_dir / "Parsed_Data"
        source_dir = root_dir / "Source_Data"

    return root_dir, parsed_dir, source_dir


def _clean_ticker(raw: Any) -> str:
    sym = str(raw or "").strip().upper()
    if not sym or sym.upper() == "NAN":
        return ""
    return sym.replace(".", "-")


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _load_sector_map_from_csv(source_dir: Path, parsed_dir: Path) -> dict[str, str]:
    """Optional GICS sector lookup from local S&P 500 constituent CSV if present."""
    sector_map: dict[str, str] = {}
    for folder in (source_dir, parsed_dir):
        for fname in ("sp500_constituents.csv", "sp500_tickers.csv"):
            csv_path = folder / fname
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    sym_col = next(
                        (c for c in ("Symbol", "Ticker", "symbol", "ticker") if c in df.columns),
                        None,
                    )
                    sec_col = next(
                        (
                            c
                            for c in ("GICS Sector", "Sector", "gics_sector", "sector")
                            if c in df.columns
                        ),
                        None,
                    )
                    if sym_col and sec_col:
                        for _, row in df.iterrows():
                            cleaned = _clean_ticker(row.get(sym_col))
                            sec_val = str(row.get(sec_col) or "").strip()
                            if cleaned and sec_val and cleaned not in sector_map:
                                sector_map[cleaned] = sec_val
                        if sector_map:
                            return sector_map
                except Exception:
                    continue
    return sector_map


def fetch_sp500_tickers(max_tickers: int | None = None) -> tuple[list[str], str, list[str]]:
    """
    Fetch ~503 current S&P 500 constituent tickers from Wikipedia, local CSV
    cache, or fallback list.

    Returns:
        `(tickers, source_label, warnings)`
    """
    _, parsed_dir, source_dir = _resolve_dirs()
    warnings: list[str] = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    try:
        resp = requests.get(WIKIPEDIA_SP500_URL, headers=headers, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        for tbl in tables:
            cols = {str(c).strip(): c for c in tbl.columns}
            sym_col = cols.get("Symbol") or cols.get("Ticker")
            if sym_col is not None and len(tbl) >= 400:
                tickers: list[str] = []
                for raw_sym in tbl[sym_col].tolist():
                    cleaned = _clean_ticker(raw_sym)
                    if cleaned and cleaned not in tickers:
                        tickers.append(cleaned)
                if tickers:
                    if isinstance(max_tickers, int) and max_tickers > 0:
                        tickers = tickers[:max_tickers]
                    return tickers, "wikipedia_sp500_constituents", warnings
    except Exception as exc:
        warnings.append(f"Wikipedia S&P 500 fetch failed: {exc}")

    for folder in (source_dir, parsed_dir):
        for fname in ("sp500_constituents.csv", "sp500_tickers.csv"):
            csv_path = folder / fname
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    col = next(
                        (c for c in ("Symbol", "Ticker", "symbol", "ticker") if c in df.columns),
                        None,
                    )
                    if col:
                        tickers = []
                        for raw_sym in df[col].tolist():
                            cleaned = _clean_ticker(raw_sym)
                            if cleaned and cleaned not in tickers:
                                tickers.append(cleaned)
                        if tickers:
                            if isinstance(max_tickers, int) and max_tickers > 0:
                                tickers = tickers[:max_tickers]
                            return tickers, f"local_csv:{csv_path}", warnings
                except Exception as exc:
                    warnings.append(f"Failed reading {csv_path}: {exc}")

    fallback = list(
        dict.fromkeys(_clean_ticker(t) for t in FALLBACK_SP500_TICKERS if _clean_ticker(t))
    )
    if isinstance(max_tickers, int) and max_tickers > 0:
        fallback = fallback[:max_tickers]
    warnings.append("Using fallback S&P 500 ticker list.")
    return fallback, "fallback_sp500_tickers", warnings


def _pick_row_series(stmt: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series | None:
    if stmt is None or not isinstance(stmt, pd.DataFrame) or stmt.empty:
        return None
    idx_map = {str(idx).strip().lower(): idx for idx in stmt.index}
    for cand in candidates:
        key = cand.strip().lower()
        if key in idx_map:
            return pd.to_numeric(stmt.loc[idx_map[key]], errors="coerce")
    for label_lc, orig_idx in idx_map.items():
        for cand in candidates:
            if cand.strip().lower() in label_lc:
                return pd.to_numeric(stmt.loc[orig_idx], errors="coerce")
    return None


def compute_sp500_margins_from_tickers(
    tickers: Iterable[str],
    pause_sec: float = 0.05,
    sector_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[str]]:
    """
    Pull quarterly income statements across all provided S&P 500 tickers via
    `yfinance` and compute:
      1) Quarterly aggregate operating & net profit margins across the index
      2) Per-ticker latest/quarterly operating & net profit margins
    """
    _, parsed_dir, source_dir = _resolve_dirs()
    resolved_sectors = (
        sector_map if sector_map is not None else _load_sector_map_from_csv(source_dir, parsed_dir)
    )

    clean_tickers: list[str] = []
    for raw in tickers:
        sym = _clean_ticker(raw)
        if sym and sym not in clean_tickers:
            clean_tickers.append(sym)

    warnings: list[str] = []
    q_records: list[dict[str, Any]] = []
    per_ticker: dict[str, dict[str, Any]] = {}

    for tkr in clean_tickers:
        sec_label = resolved_sectors.get(tkr)
        try:
            q_stmt = yf.Ticker(tkr).quarterly_income_stmt
            if q_stmt is None or not isinstance(q_stmt, pd.DataFrame) or q_stmt.empty:
                warnings.append(f"{tkr}: empty quarterly_income_stmt")
                entry: dict[str, Any] = {"status": "no_data", "quarters": []}
                if sec_label:
                    entry["sector"] = sec_label
                per_ticker[tkr] = entry
                continue

            rev_s = _pick_row_series(q_stmt, ("Total Revenue", "Operating Revenue", "Revenue"))
            op_s = _pick_row_series(q_stmt, ("Operating Income", "EBIT"))
            net_s = _pick_row_series(
                q_stmt,
                ("Net Income Common Stockholders", "Net Income", "Net Income Continuous Operations"),
            )

            if rev_s is None or (op_s is None and net_s is None):
                warnings.append(f"{tkr}: missing revenue or operating/net income lines")
                entry = {"status": "incomplete_statement", "quarters": []}
                if sec_label:
                    entry["sector"] = sec_label
                per_ticker[tkr] = entry
                continue

            ticker_q_list: list[dict[str, Any]] = []
            for dt_col in q_stmt.columns:
                q_dt = pd.to_datetime(dt_col, errors="coerce")
                if pd.isna(q_dt):
                    continue
                rev_val = _to_float(rev_s.get(dt_col))
                if rev_val is None or rev_val <= 0:
                    continue

                op_val = _to_float(op_s.get(dt_col)) if op_s is not None else None
                net_val = _to_float(net_s.get(dt_col)) if net_s is not None else None

                op_m = round((op_val / rev_val) * 100.0, 2) if op_val is not None else None
                net_m = round((net_val / rev_val) * 100.0, 2) if net_val is not None else None

                q_end = q_dt.to_period("Q").to_timestamp("Q")
                q_records.append(
                    {
                        "quarter_end": q_end,
                        "ticker": tkr,
                        "revenue": rev_val,
                        "operating_income": op_val if op_val is not None else np.nan,
                        "net_income": net_val if net_val is not None else np.nan,
                    }
                )
                ticker_q_list.append(
                    {
                        "date": q_dt.strftime("%Y-%m-%d"),
                        "quarter": str(q_dt.to_period("Q")),
                        "revenue": rev_val,
                        "operating_income": op_val,
                        "net_income": net_val,
                        "operating_margin_pct": op_m,
                        "net_margin_pct": net_m,
                    }
                )

            ticker_q_list.sort(key=lambda item: item["date"])
            latest_q = ticker_q_list[-1] if ticker_q_list else {}
            entry = {
                "status": "ok" if ticker_q_list else "no_valid_quarters",
                "latest_quarter": latest_q.get("quarter"),
                "latest_date": latest_q.get("date"),
                "latest_operating_margin_pct": latest_q.get("operating_margin_pct"),
                "latest_net_margin_pct": latest_q.get("net_margin_pct"),
                "quarters": ticker_q_list,
            }
            if sec_label:
                entry["sector"] = sec_label
            per_ticker[tkr] = entry
        except Exception as exc:
            warnings.append(f"{tkr}: {exc}")
            entry = {"status": "error", "error": str(exc), "quarters": []}
            if sec_label:
                entry["sector"] = sec_label
            per_ticker[tkr] = entry

        if pause_sec > 0:
            time.sleep(pause_sec)

    if not q_records:
        return (
            pd.DataFrame(
                columns=["operating_margin_pct", "net_margin_pct", "value", "companies_count"]
            ),
            per_ticker,
            warnings,
        )

    raw_q = pd.DataFrame(q_records)
    agg = (
        raw_q.groupby("quarter_end", as_index=True)
        .agg(
            revenue_sum=("revenue", "sum"),
            op_inc_sum=("operating_income", "sum"),
            net_inc_sum=("net_income", "sum"),
            companies_count=("ticker", "nunique"),
        )
        .sort_index()
    )

    agg["operating_margin_pct"] = ((agg["op_inc_sum"] / agg["revenue_sum"]) * 100.0).round(2)
    agg["net_margin_pct"] = ((agg["net_inc_sum"] / agg["revenue_sum"]) * 100.0).round(2)
    agg["value"] = agg["net_margin_pct"].combine_first(agg["operating_margin_pct"]).round(2)

    return (
        agg[["operating_margin_pct", "net_margin_pct", "value", "companies_count"]],
        per_ticker,
        warnings,
    )


def build_sp500_margin_payload(
    tickers: Iterable[str] | None = None,
    max_tickers: int | None = None,
    pause_sec: float = 0.05,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Build S&P 500 quarterly margin series and per-ticker margin records across
    the S&P 500 constituent universe (~503 stocks) and save to
    `Parsed_Data/sp500_margin.json`.
    """
    _, parsed_dir, source_dir = _resolve_dirs()
    out_file = Path(output_path) if output_path is not None else (parsed_dir / "sp500_margin.json")
    sector_map = _load_sector_map_from_csv(source_dir, parsed_dir)

    warnings: list[str] = []
    if tickers is None:
        selected_tickers, ticker_source, list_warnings = fetch_sp500_tickers(max_tickers=max_tickers)
        warnings.extend(list_warnings)
    else:
        selected_tickers = []
        for raw in tickers:
            sym = _clean_ticker(raw)
            if sym and sym not in selected_tickers:
                selected_tickers.append(sym)
        if isinstance(max_tickers, int) and max_tickers > 0:
            selected_tickers = selected_tickers[:max_tickers]
        ticker_source = "explicit_tickers"

    q_df, per_ticker, calc_warnings = compute_sp500_margins_from_tickers(
        tickers=selected_tickers,
        pause_sec=pause_sec,
        sector_map=sector_map,
    )
    warnings.extend(calc_warnings)

    timeseries: list[dict[str, Any]] = []
    if not q_df.empty:
        for idx, row in q_df.iterrows():
            q_period = pd.Timestamp(idx).to_period("Q")
            timeseries.append(
                {
                    "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
                    "quarter": str(q_period),
                    "operating_margin_pct": _to_float(row.get("operating_margin_pct")),
                    "net_margin_pct": _to_float(row.get("net_margin_pct")),
                    "value": _to_float(row.get("value")),
                    "companies_count": int(row.get("companies_count", 0)),
                }
            )

    latest = timeseries[-1] if timeseries else {}
    prior = timeseries[-2] if len(timeseries) >= 2 else {}

    op_latest = _to_float(latest.get("operating_margin_pct"))
    op_prior = _to_float(prior.get("operating_margin_pct"))
    net_latest = _to_float(latest.get("net_margin_pct"))
    net_prior = _to_float(prior.get("net_margin_pct"))

    op_qoq = (
        round(op_latest - op_prior, 2)
        if (op_latest is not None and op_prior is not None)
        else None
    )
    net_qoq = (
        round(net_latest - net_prior, 2)
        if (net_latest is not None and net_prior is not None)
        else None
    )

    loaded_count = sum(1 for v in per_ticker.values() if v.get("status") == "ok")

    payload: dict[str, Any] = {
        "as_of": latest.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cadence": "quarterly",
        "ticker_source": ticker_source,
        "tickers_requested": selected_tickers,
        "ticker_count": len(selected_tickers),
        "tickers_loaded": loaded_count,
        "latest_operating_margin_pct": op_latest,
        "prior_operating_margin_pct": op_prior,
        "operating_margin_qoq_pp": op_qoq,
        "latest_net_margin_pct": net_latest,
        "prior_net_margin_pct": net_prior,
        "net_margin_qoq_pp": net_qoq,
        "latest_value": net_latest if net_latest is not None else op_latest,
        "prior_value": net_prior if net_prior is not None else op_prior,
        "preserved_existing_file": False,
        "warnings": warnings,
        "timeseries": timeseries,
        "by_ticker": per_ticker,
    }

    if not timeseries and out_file.exists():
        warnings.append(f"Computed 0 valid quarters; keeping existing {out_file} intact.")
        payload["preserved_existing_file"] = True
        return payload

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute quarterly S&P 500 operating and net profit margins."
    )
    parser.add_argument(
        "--max-tickers",
        type=int,
        default=None,
        help="Optional cap on number of tickers (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--pause-sec",
        type=float,
        default=0.05,
        help="Sleep delay between yfinance requests in seconds (default: 0.05).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom path for sp500_margin.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse_args(argv)
    _, parsed_dir, _ = _resolve_dirs()
    out_path = args.output if args.output is not None else (parsed_dir / "sp500_margin.json")

    print("Fetching S&P 500 constituents and computing quarterly operating & net profit margins...")
    res = build_sp500_margin_payload(
        max_tickers=args.max_tickers,
        pause_sec=args.pause_sec,
        output_path=out_path,
    )
    for w in res.get("warnings", [])[:15]:
        print(f"[Warning] {w}")
    print(
        f"Source: {res.get('ticker_source')} | "
        f"Tickers Loaded: {res.get('tickers_loaded')}/{res.get('ticker_count')} | "
        f"Cadence: {res.get('cadence')} | As Of: {res.get('as_of')}"
    )
    print(
        f"Latest Operating Margin: {res.get('latest_operating_margin_pct')}% "
        f"(QoQ: {res.get('operating_margin_qoq_pp')} pp) | "
        f"Latest Net Margin: {res.get('latest_net_margin_pct')}% "
        f"(QoQ: {res.get('net_margin_qoq_pp')} pp)"
    )
    if res.get("preserved_existing_file"):
        print(f"Preserved existing JSON at: {out_path} (no new quarters computed)")
    else:
        print(f"Saved JSON to: {out_path}")
    return res


if __name__ == "__main__":
    main()