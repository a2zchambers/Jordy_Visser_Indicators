#!/usr/bin/env python3
"""
rsi_json_loader.py — Load and normalize multi-timeframe S&P 500 RSI JSON snapshots.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


RSI_JSON_FILES: dict[str, str] = {
    "14d": "sp500_rsi.json",
    "20d": "sp500_rsi_20d.json",
    "50d": "sp500_rsi_50d.json",
    "200d": "sp500_rsi_200d.json",
}


def normalize_rsi_snapshot(raw: dict, window_label: str) -> dict:
    """Normalize a snapshot JSON dict into a dashboard/chart-friendly payload."""
    rows = raw.get("rows", [])
    df = pd.DataFrame(rows) if rows else pd.DataFrame()

    rsi_col = next((c for c in df.columns if c.lower().startswith("rsi")), None)
    breadth_rsi: float | None = None
    advancing_pct: float | None = None

    if not df.empty and rsi_col:
        rsi_series = pd.to_numeric(df[rsi_col], errors="coerce").dropna()
        if not rsi_series.empty:
            breadth_rsi = round(float(rsi_series.mean()), 1)
            # Proxy for constituent strength/advancing breadth (% above RSI 50)
            advancing_pct = round(float((rsi_series > 50).mean() * 100), 1)

    snap_date = raw.get("date") or (raw.get("computed_at", "")[:10] or "N/A")
    existing_history = raw.get("history")
    if isinstance(existing_history, list) and existing_history:
        history = existing_history
    elif breadth_rsi is not None:
        history = [{"date": snap_date, "rsi": breadth_rsi, "spy_rsi": raw.get("spy_rsi")}]
    else:
        history = []

    return {
        "window": window_label,
        "date": snap_date,
        "rsi_period": raw.get("rsi_period"),
        "spy_rsi": raw.get("spy_rsi"),
        "breadth_rsi": breadth_rsi,
        "advancing_pct": advancing_pct,
        "tickers_expected": raw.get("tickers_expected"),
        "tickers_used": raw.get("tickers_used"),
        "coverage_pct": raw.get("coverage_pct"),
        "missing": raw.get("missing", []),
        "summary": raw.get("summary", {}),
        "rows": rows,
        "rows_df": df,
        "rsi_col": rsi_col,
        "history": history,
        "computed_at": raw.get("computed_at"),
    }


def load_rsi_windows_from_json(
    base_dir: str | Path = ".",
    file_map: dict[str, str] | None = None,
) -> dict[str, dict]:
    """
    Load 14d, 20d, 50d, and 200d RSI JSON files from `base_dir`.
    Returns a dict keyed by '14d', '20d', '50d', '200d'.
    """
    root = Path(base_dir)
    mapping = file_map or RSI_JSON_FILES
    loaded: dict[str, dict] = {}

    for window, filename in mapping.items():
        path = root / filename
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            loaded[window] = normalize_rsi_snapshot(raw, window)
        except Exception as exc:
            loaded[window] = {
                "window": window,
                "error": str(exc),
                "breadth_rsi": None,
                "rows_df": pd.DataFrame(),
                "history": [],
            }

    return loaded


def build_multi_rsi_lookup(rsi_windows: dict[str, dict]) -> pd.DataFrame:
    """
    Merge per-ticker RSI columns across 14d, 20d, 50d, and 200d JSON snapshots
    into a single wide DataFrame keyed by `Ticker`.
    """
    merged: pd.DataFrame | None = None

    for window in ("14d", "20d", "50d", "200d"):
        payload = rsi_windows.get(window)
        if not isinstance(payload, dict):
            continue
        df = payload.get("rows_df")
        rsi_col = payload.get("rsi_col")
        if df is None or df.empty or "Ticker" not in df.columns or not rsi_col:
            continue

        sub = df[["Ticker", rsi_col]].copy()
        if "Signal" in df.columns:
            sub = sub.rename(columns={"Signal": f"Signal {window}"})
        if "vs SPY" in df.columns:
            sub = sub.rename(columns={"vs SPY": f"vs SPY {window}"})

        if merged is None:
            merged = sub
        else:
            merged = pd.merge(merged, sub, on="Ticker", how="outer")

    return merged if merged is not None else pd.DataFrame()