"""
etf_breadth_loader.py — Shared loader and multi-horizon RSI breadth calculator
for modular US ETF ticker files (e.g., xlk.py, xlp.py, xlre.py, xlu.py, xlv.py,
xly.py, soxx.py, xlb.py, xlc.py, xle.py, xlf.py, xli.py).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_WINDOWS: tuple[int, ...] = (14, 20, 50, 200)
DEFAULT_ETF_MODULES: tuple[str, ...] = (
    "xlk",
    "xlp",
    "xlre",
    "xlu",
    "xlv",
    "xly",
    "soxx",
    "qqq",
    "xlb",
    "xlc",
    "xle",
    "xlf",
    "xli",
)


def to_yf_symbol(ticker: str) -> str:
    """Convert dot-separated tickers (e.g. BRK.B) to Yahoo Finance format (BRK-B)."""
    return str(ticker).strip().upper().replace(".", "-")


def discover_etf_modules(
    search_dir: str | Path | None = None,
    fallback_modules: tuple[str, ...] = DEFAULT_ETF_MODULES,
) -> list[str]:
    """Find per-ETF modules in search_dir that expose HOLDINGS and ETF_SYMBOL."""
    base_dir = Path(search_dir) if search_dir is not None else Path(__file__).resolve().parent
    found: list[str] = []

    for py_file in sorted(base_dir.glob("*.py")):
        stem = py_file.stem
        if stem.startswith("_") or stem in {"app", "etf_breadth_loader", "etf_breadth_ui"}:
            continue
        try:
            mod = importlib.import_module(stem)
            if hasattr(mod, "HOLDINGS") and hasattr(mod, "ETF_SYMBOL"):
                found.append(stem)
        except Exception:
            continue

    if found:
        return found

    available_fallback: list[str] = []
    for name in fallback_modules:
        try:
            mod = importlib.import_module(name)
            if hasattr(mod, "HOLDINGS") and hasattr(mod, "ETF_SYMBOL"):
                available_fallback.append(name)
        except Exception:
            continue
    return available_fallback


def load_etf_definitions(
    module_names: list[str] | tuple[str, ...] | None = None,
    search_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load standardized ETF definitions from per-ETF modules."""
    target_names = (
        list(module_names)
        if module_names is not None
        else discover_etf_modules(search_dir=search_dir)
    )
    definitions: dict[str, dict[str, Any]] = {}

    for mod_name in target_names:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue

        etf_sym = str(getattr(mod, "ETF_SYMBOL", mod_name)).strip().upper()
        sector = str(getattr(mod, "SECTOR_NAME", "Unknown")).strip()
        raw_holdings = getattr(mod, "HOLDINGS", [])

        holdings: list[dict[str, Any]] = []
        for item in raw_holdings:
            tkr = str(item.get("ticker", "")).strip().upper()
            if not tkr:
                continue
            holdings.append(
                {
                    "ticker": tkr,
                    "yf_ticker": to_yf_symbol(tkr),
                    "company": str(item.get("company", tkr)).strip(),
                    "weight": float(item.get("weight", 0.0)),
                }
            )

        if holdings:
            definitions[etf_sym] = {
                "module": mod_name,
                "etf": etf_sym,
                "sector": sector,
                "holdings": holdings,
            }

    return definitions


def compute_rsi_series(closes: pd.Series, window: int) -> pd.Series:
    """Compute rolling RSI series for a given lookback window."""
    s = pd.to_numeric(closes, errors="coerce").dropna()
    if len(s) <= window:
        return pd.Series(dtype=float)

    delta = s.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta.clip(upper=0.0))

    avg_gain = gains.rolling(window=window, min_periods=window).mean()
    avg_loss = losses.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def download_unique_closes(
    tickers: list[str] | set[str],
    period: str = "2y",
) -> dict[str, pd.Series]:
    """Download daily close prices once per unique US ticker, keyed by canonical ticker."""
    canonical_to_yf: dict[str, str] = {}
    for raw in tickers:
        clean = str(raw).strip().upper()
        if clean:
            canonical_to_yf[clean] = to_yf_symbol(clean)

    if not canonical_to_yf:
        return {}

    yf_symbols = sorted(set(canonical_to_yf.values()))
    df = yf.download(
        tickers=yf_symbols,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    yf_closes: dict[str, pd.Series] = {}
    if df is not None and not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
            level0 = set(df.columns.get_level_values(0))
            for sym in yf_symbols:
                if sym in level0 and "Close" in df[sym]:
                    s = pd.to_numeric(df[sym]["Close"], errors="coerce").dropna()
                    if not s.empty:
                        yf_closes[sym] = s
        elif "Close" in df.columns:
            s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            if not s.empty:
                yf_closes[yf_symbols[0]] = s

    closes_by_canonical: dict[str, pd.Series] = {}
    for canon, yf_sym in canonical_to_yf.items():
        if yf_sym in yf_closes:
            closes_by_canonical[canon] = yf_closes[yf_sym]

    return closes_by_canonical


def calculate_etf_breadth_metrics(
    etf_definitions: dict[str, dict[str, Any]] | None = None,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    period: str = "2y",
    refresh_nonce: int = 0,
) -> dict[str, Any]:
    """
    Compute holdings RSI and aggregated ETF breadth metrics across target windows.
    `refresh_nonce` is accepted so Streamlit cache keys can bust cleanly on refresh.
    """
    _ = refresh_nonce
    defs = etf_definitions if etf_definitions is not None else load_etf_definitions()
    if not defs:
        return {
            "holdings_df": pd.DataFrame(),
            "summary_df": pd.DataFrame(),
            "missing_tickers": [],
            "errors": ["No ETF module definitions found."],
        }

    all_tickers: set[str] = set()
    for info in defs.values():
        for h in info["holdings"]:
            all_tickers.add(h["ticker"])

    closes_map = download_unique_closes(sorted(all_tickers), period=period)
    missing_tickers = sorted(t for t in all_tickers if len(closes_map.get(t, pd.Series(dtype=float))) == 0)

    holdings_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for etf_sym, info in defs.items():
        sector = info["sector"]
        etf_rows: list[dict[str, Any]] = []

        for h in info["holdings"]:
            tkr = h["ticker"]
            closes = closes_map.get(tkr, pd.Series(dtype=float))
            row: dict[str, Any] = {
                "ETF": etf_sym,
                "Sector": sector,
                "Ticker": tkr,
                "Company": h["company"],
                "Weight (%)": float(h["weight"]),
                "Bars": int(len(closes)),
            }
            for w in windows:
                rsi_s = compute_rsi_series(closes, window=w).dropna()
                row[f"RSI {w}d"] = round(float(rsi_s.iloc[-1]), 2) if not rsi_s.empty else np.nan
            holdings_rows.append(row)
            etf_rows.append(row)

        etf_df = pd.DataFrame(etf_rows)
        summary: dict[str, Any] = {
            "ETF": etf_sym,
            "Sector": sector,
            "Holdings Count": int(len(etf_df)),
            "Total Weight (%)": round(float(etf_df["Weight (%)"].sum()), 2) if not etf_df.empty else 0.0,
        }

        for w in windows:
            col = f"RSI {w}d"
            valid = etf_df.dropna(subset=[col, "Weight (%)"]).copy()
            summary[f"Valid ({w}d)"] = f"{len(valid)}/{len(etf_df)}"

            if valid.empty:
                summary[f"Weighted RSI {w}d"] = np.nan
                summary[f"Mean RSI {w}d"] = np.nan
                summary[f"Median RSI {w}d"] = np.nan
                summary[f"% > 50 ({w}d)"] = np.nan
                continue

            w_sum = float(valid["Weight (%)"].sum())
            w_rsi = (
                float((valid[col] * valid["Weight (%)"]).sum() / w_sum)
                if w_sum > 0
                else float(valid[col].mean())
            )
            summary[f"Weighted RSI {w}d"] = round(w_rsi, 2)
            summary[f"Mean RSI {w}d"] = round(float(valid[col].mean()), 2)
            summary[f"Median RSI {w}d"] = round(float(valid[col].median()), 2)
            summary[f"% > 50 ({w}d)"] = round(float((valid[col] > 50.0).mean() * 100.0), 1)

        summary_rows.append(summary)

    holdings_df = pd.DataFrame(holdings_rows)
    summary_df = pd.DataFrame(summary_rows)

    return {
        "holdings_df": holdings_df,
        "summary_df": summary_df,
        "missing_tickers": missing_tickers,
        "errors": [],
    }