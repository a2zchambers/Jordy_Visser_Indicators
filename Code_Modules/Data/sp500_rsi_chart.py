#!/usr/bin/env python3
"""
Code_Modules/Data/sp500_rsi_timeseries_pipeline.py

Time-series pipeline for S&P 500 Multi-Timeframe Constituent RSI (14d, 20d,
50d, 200d), SPY-relative spreads, and daily breadth timeseries for Gate 0 /
multi-horizon charting.

VS Code Setup & Quick Run:
  1. Ensure packages are installed in your active VS Code Python environment:
       pip install numpy pandas requests yfinance
  2. Place constituents CSV at Source_Data/sp500_constituents.csv (or pass
     constituents_file=Path("...")). If missing, get_constituents_df() can
     optionally fetch from the public S&P 500 GitHub CSV when allow_web_fallback=True.
  3. Run directly in VS Code terminal or via "Run Python File":
       python3 Code_Modules/Data/sp500_rsi_timeseries_pipeline.py

Troubleshooting:
  - ImportError on `config`: The fallback classes below create `./Source_Data` and
    `./Parsed_Data` relative to the current working directory if `config.py` is
    not on `PYTHONPATH`.
  - Empty SPY or ticker series: yfinance occasionally rate-limits or drops a bar;
    check your network connection and re-run.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    from config import Parsed_Data, Source_Data
except ImportError:
    class Source_Data:
        CONSTITUENTS = Path("Source_Data/sp500_constituents.csv")

    class Parsed_Data:
        DIR = Path("Parsed_Data")

SCHEMA_VERSION = "1.1-ts"
LOOKBACK_PERIOD = "2y"
MIN_TARGET_BARS = 350
MIN_VALID_BARS = 250
RSI_HORIZONS = (14, 20, 50, 200)
PUBLIC_SP500_CSV_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return None if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return None


def _round_opt(val: float | None, digits: int = 1) -> float | None:
    if val is None:
        return None
    return round(val, digits)


def compute_wilder_rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Compute Wilder's smoothed RSI across all dates for an Adjusted Close series."""
    s = pd.to_numeric(close, errors="coerce").dropna()
    if len(s) <= period:
        return pd.Series(dtype="float64", index=s.index)

    delta = s.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta.clip(upper=0.0))

    avg_gain = gains.iloc[1 : period + 1].mean()
    avg_loss = losses.iloc[1 : period + 1].mean()

    rsi_vals: list[float] = [np.nan] * period
    alpha = 1.0 / float(period)

    for idx in range(period + 1, len(s)):
        avg_gain = (1.0 - alpha) * avg_gain + alpha * float(gains.iloc[idx])
        avg_loss = (1.0 - alpha) * avg_loss + alpha * float(losses.iloc[idx])
        if avg_loss == 0.0:
            rsi = 100.0 if avg_gain > 0.0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi_vals.append(rsi)

    return pd.Series([np.nan] + rsi_vals, index=s.index, dtype="float64").dropna()


def load_constituents(
    csv_path: Path | None = None,
    allow_web_fallback: bool = False,
) -> list[dict[str, str]]:
    """Load constituents from Source_Data/sp500_constituents.csv (or optional web fallback)."""
    path = csv_path or Path(Source_Data.CONSTITUENTS)

    if path.exists():
        df = pd.read_csv(path)
    elif allow_web_fallback:
        resp = requests.get(PUBLIC_SP500_CSV_URL, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
    else:
        raise FileNotFoundError(f"Constituents CSV not found: {path}")

    t_col = next((c for c in ("Ticker", "Symbol", "ticker", "symbol") if c in df.columns), None)
    s_col = next(
        (c for c in ("Sector", "GICS Sector", "sector", "gics_sector") if c in df.columns),
        None,
    )
    if not t_col:
        raise ValueError(f"Missing ticker column in {path}")

    constituents: list[dict[str, str]] = []
    seen: set[str] = set()
    for _, r in df.iterrows():
        tkr = str(r[t_col]).strip().upper()
        if not tkr or tkr in seen:
            continue
        seen.add(tkr)
        sec = str(r[s_col]).strip() if s_col and pd.notna(r[s_col]) else "Unknown"
        constituents.append({"Ticker": tkr, "Sector": sec})
    return constituents


def fetch_adjusted_close(tickers: list[str], period: str = LOOKBACK_PERIOD) -> dict[str, pd.Series]:
    """Download Adjusted Close series via yfinance handling dot-tickers and batches."""
    if not tickers:
        return {}

    yf_symbols = [t.replace(".", "-") for t in tickers]
    sym_to_tkr = dict(zip(yf_symbols, tickers))

    raw = yf.download(
        tickers=yf_symbols,
        period=period,
        auto_adjust=True,
        actions=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    out: dict[str, pd.Series] = {}
    if raw is None or raw.empty:
        return {t: pd.Series(dtype="float64") for t in tickers}

    if len(yf_symbols) == 1:
        sym = yf_symbols[0]
        tkr = sym_to_tkr[sym]
        col = "Close" if "Close" in raw.columns else raw.columns[0]
        out[tkr] = pd.to_numeric(raw[col], errors="coerce").dropna()
        return out

    for sym, tkr in sym_to_tkr.items():
        try:
            if isinstance(raw.columns, pd.MultiIndex) and sym in raw.columns.get_level_values(0):
                sub = raw[sym]
                col = "Close" if "Close" in sub.columns else sub.columns[0]
                out[tkr] = pd.to_numeric(sub[col], errors="coerce").dropna()
            elif sym in raw.columns:
                out[tkr] = pd.to_numeric(raw[sym], errors="coerce").dropna()
            else:
                out[tkr] = pd.Series(dtype="float64")
        except Exception:
            out[tkr] = pd.Series(dtype="float64")

    return out


def write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    """Write JSON to a temp file and atomically replace target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target_path.stem}_",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def build_rsi_timeseries_frames(
    constituents: list[dict[str, str]],
    close_map: dict[str, pd.Series],
    spy_close: pd.Series,
    horizons: tuple[int, ...] = RSI_HORIZONS,
    include_valid_only: bool = True,
) -> dict[str, Any]:
    """
    Build full date-indexed time series across 14d, 20d, 50d, and 200d horizons.

    Returns:
      - 'as_of': latest SPY date string (YYYY-MM-DD)
      - 'spy_rsi_df': date-indexed DataFrame of SPY RSI per horizon ('spy_rsi_14d', ...)
      - 'horizon_rsi_dfs': dict mapping horizon (14, 20, 50, 200) -> DataFrame (index=Date, cols=Tickers)
      - 'horizon_spread_dfs': dict mapping horizon -> DataFrame of (Ticker RSI - SPY RSI)
      - 'breadth_df': date-indexed DataFrame of daily breadth metrics across horizons
      - 'long_df': tidy long-format DataFrame ['Date', 'Ticker', 'Sector', 'Horizon', 'RSI', 'vs_SPY']
    """
    spy_clean = pd.to_numeric(spy_close, errors="coerce").dropna()
    if spy_clean.empty:
        raise ValueError("SPY close series is empty; cannot align RSI time series.")

    spy_clean.index = pd.to_datetime(spy_clean.index).tz_localize(None)
    as_of = str(pd.Timestamp(spy_clean.index[-1]).date())

    sector_map: dict[str, str] = {}
    eligible_tickers: list[str] = []
    for item in constituents:
        tkr = item["Ticker"]
        sec = item["Sector"]
        sector_map[tkr] = sec
        c_s = pd.to_numeric(close_map.get(tkr, pd.Series(dtype="float64")), errors="coerce").dropna()
        c_s.index = pd.to_datetime(c_s.index).tz_localize(None)
        bars = int(len(c_s))
        if bars == 0:
            continue
        if include_valid_only and bars < MIN_VALID_BARS:
            continue
        eligible_tickers.append(tkr)

    spy_rsi_map: dict[str, pd.Series] = {}
    for h in horizons:
        spy_rsi_map[f"spy_rsi_{h}d"] = compute_wilder_rsi_series(spy_clean, h)
    spy_rsi_df = pd.DataFrame(spy_rsi_map).sort_index()

    horizon_rsi_dfs: dict[int, pd.DataFrame] = {}
    horizon_spread_dfs: dict[int, pd.DataFrame] = {}
    breadth_blocks: list[pd.DataFrame] = []
    long_frames: list[pd.DataFrame] = []

    for h in horizons:
        h_label = f"{h}d"
        spy_h = spy_rsi_df[f"spy_rsi_{h_label}"].dropna()

        ticker_series: dict[str, pd.Series] = {}
        for tkr in eligible_tickers:
            c_s = pd.to_numeric(close_map[tkr], errors="coerce").dropna()
            c_s.index = pd.to_datetime(c_s.index).tz_localize(None)
            s_rsi = compute_wilder_rsi_series(c_s, h)
            if not s_rsi.empty:
                ticker_series[tkr] = s_rsi

        rsi_df = pd.DataFrame(ticker_series).sort_index()
        common_dates = rsi_df.index.intersection(spy_h.index)
        rsi_df = rsi_df.loc[common_dates]
        spy_aligned = spy_h.loc[common_dates]

        spread_df = rsi_df.sub(spy_aligned, axis=0)
        horizon_rsi_dfs[h] = rsi_df.round(2)
        horizon_spread_dfs[h] = spread_df.round(2)

        cov = rsi_df.notna().sum(axis=1)
        outperf = (spread_df > 15.0).sum(axis=1)
        above = ((spread_df > 5.0) & (spread_df <= 15.0)).sum(axis=1)
        in_line = ((spread_df >= -5.0) & (spread_df <= 5.0)).sum(axis=1)
        below = ((spread_df >= -15.0) & (spread_df < -5.0)).sum(axis=1)
        oversold_rel = (spread_df < -15.0).sum(axis=1)

        h_breadth = pd.DataFrame(
            {
                f"spy_rsi_{h_label}": spy_aligned.round(2),
                f"median_rsi_{h_label}": rsi_df.median(axis=1).round(2),
                f"mean_rsi_{h_label}": rsi_df.mean(axis=1).round(2),
                f"oversold_rel_{h_label}": oversold_rel,
                f"below_{h_label}": below,
                f"in_line_{h_label}": in_line,
                f"above_{h_label}": above,
                f"outperforming_{h_label}": outperf,
                f"pct_oversold_rel_{h_label}": (
                    oversold_rel / cov.replace(0, np.nan) * 100.0
                ).round(2),
                f"coverage_{h_label}": cov,
            },
            index=common_dates,
        )
        breadth_blocks.append(h_breadth)

        date_col = rsi_df.index.name or "index"
        melted_rsi = rsi_df.reset_index().melt(
            id_vars=date_col,
            var_name="Ticker",
            value_name="RSI",
        )
        melted_spread = spread_df.reset_index().melt(
            id_vars=date_col,
            var_name="Ticker",
            value_name="vs_SPY",
        )
        merged_long = pd.merge(melted_rsi, melted_spread, on=[date_col, "Ticker"], how="inner")
        merged_long = merged_long.rename(columns={date_col: "Date"})
        merged_long["Sector"] = merged_long["Ticker"].map(sector_map).fillna("Unknown")
        merged_long["Horizon"] = h_label
        merged_long = merged_long.dropna(subset=["RSI"])
        merged_long["RSI"] = merged_long["RSI"].round(2)
        merged_long["vs_SPY"] = merged_long["vs_SPY"].round(2)
        long_frames.append(merged_long[["Date", "Ticker", "Sector", "Horizon", "RSI", "vs_SPY"]])

    breadth_df = pd.concat(breadth_blocks, axis=1).sort_index()
    breadth_df.index.name = "Date"
    long_df = (
        pd.concat(long_frames, ignore_index=True)
        if long_frames
        else pd.DataFrame(columns=["Date", "Ticker", "Sector", "Horizon", "RSI", "vs_SPY"])
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": as_of,
        "min_target_bars": MIN_TARGET_BARS,
        "spy_rsi_df": spy_rsi_df.round(2),
        "horizon_rsi_dfs": horizon_rsi_dfs,
        "horizon_spread_dfs": horizon_spread_dfs,
        "breadth_df": breadth_df,
        "long_df": long_df,
    }


def serialize_timeseries_payload(ts_bundle: dict[str, Any]) -> dict[str, Any]:
    """Convert DataFrames in ts_bundle into a JSON-serializable time-series record list."""
    breadth_df: pd.DataFrame = ts_bundle["breadth_df"]
    records: list[dict[str, Any]] = []

    for dt_idx, row in breadth_df.iterrows():
        entry: dict[str, Any] = {"date": str(pd.Timestamp(dt_idx).date())}
        for col, val in row.items():
            fval = _to_float(val)
            if fval is None:
                entry[col] = None
            elif col.startswith(("oversold_rel_", "below_", "in_line_", "above_", "outperforming_", "coverage_")):
                entry[col] = int(round(fval))
            else:
                entry[col] = _round_opt(fval, 2)
        records.append(entry)

    return {
        "schema_version": ts_bundle["schema_version"],
        "generated_at": ts_bundle["generated_at"],
        "as_of": ts_bundle["as_of"],
        "horizons": list(RSI_HORIZONS),
        "num_dates": len(records),
        "timeseries": records,
    }


def run_timeseries_pipeline(
    output_file: Path | None = None,
    parquet_file: Path | None = None,
    constituents_file: Path | None = None,
    period: str = LOOKBACK_PERIOD,
    save_long_parquet: bool = False,
    allow_web_fallback: bool = False,
) -> dict[str, Any]:
    """Run S&P 500 14d/20d/50d/200d RSI time-series pipeline and write JSON atomically."""
    dest = output_file or (Path(Parsed_Data.DIR) / "sp500_rsi_timeseries.json")
    constituents = load_constituents(constituents_file, allow_web_fallback=allow_web_fallback)
    symbols = [c["Ticker"] for c in constituents] + ["SPY"]
    close_map = fetch_adjusted_close(symbols, period=period)
    spy_close = close_map.get("SPY", pd.Series(dtype="float64"))

    ts_bundle = build_rsi_timeseries_frames(
        constituents=constituents,
        close_map=close_map,
        spy_close=spy_close,
    )
    json_payload = serialize_timeseries_payload(ts_bundle)
    write_json_atomic(dest, json_payload)

    if save_long_parquet:
        pq_dest = parquet_file or (Path(Parsed_Data.DIR) / "sp500_rsi_timeseries_long.parquet")
        pq_dest.parent.mkdir(parents=True, exist_ok=True)
        ts_bundle["long_df"].to_parquet(pq_dest, index=False)

    return ts_bundle


if __name__ == "__main__":
    bundle = run_timeseries_pipeline()
    print(
        f"Saved v{bundle['schema_version']} -> {Path(Parsed_Data.DIR) / 'sp500_rsi_timeseries.json'} "
        f"({len(bundle['breadth_df'])} dates, as_of={bundle['as_of']})"
    )