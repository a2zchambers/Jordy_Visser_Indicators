"""
Fetch near-the-money options by sector for extreme RSI candidates, audit RSI
rows across timeframes, compute option bid-ask spreads, and save the full
run output into a JSON file.

Setup & Usage:
1. Install dependencies in your active Python environment:
   pip install numpy pandas yfinance
2. Place your input RSI JSON file (default: sp500_rsi.json) in your working
   directory, script directory, or a data subfolder (such as Parsed_Data/ or
   Source_Data/), or pass an explicit path with --rsi-file.
3. Run from terminal or VS Code:
   python fetch_rsi_options_by_sector_7.py

Troubleshooting:
- FileNotFoundError: Pass --rsi-file "/full/path/to/sp500_rsi.json".
- Empty option rows: Check oversold/overbought thresholds, verify yfinance
  returns option expirations for those tickers, or widen --near-spot-pct.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


DEFAULT_RSI_FILE = "sp500_rsi.json"
DEFAULT_OUTPUT_JSON = "spy_rsi_options_by_sector.json"


def _find_col(
    df: pd.DataFrame,
    candidates: list[str],
    contains_substrings: list[str] | None = None,
) -> str | None:
    """Find a DataFrame column by exact case-insensitive match or substring."""
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        key = name.strip().lower()
        if key in lower_map:
            return lower_map[key]
    if contains_substrings:
        for c in df.columns:
            low = str(c).strip().lower()
            if all(sub in low for sub in contains_substrings):
                return c
    return None


def _resolve_rsi_json_path(json_path: str | Path) -> Path | None:
    """Locate the RSI JSON file in cwd, script dir, or common data folders."""
    candidate = Path(json_path)
    if candidate.is_file():
        return candidate

    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    search_roots = [Path.cwd(), script_dir, script_dir.parent]
    subdirs = ["", "Parsed_Data", "Source_Data", "ETF_Tickers", "Data", "data"]

    for root in search_roots:
        for sub in subdirs:
            p = (root / sub / candidate.name) if sub else (root / candidate.name)
            if p.is_file():
                return p

    for root in search_roots:
        for sub in subdirs:
            folder = (root / sub) if sub else root
            if folder.is_dir():
                matches = sorted(folder.glob("*rsi*.json"))
                if matches:
                    return matches[0]

    return None


def filter_sane_rsi_rows(
    df: pd.DataFrame,
    max_adj_jump: float = 40.0,
    max_abs_vs_spy: float = 80.0,
    oversold_max: float = 30.0,
    overbought_min: float = 70.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split RSI rows into (valid_df, flagged_df) across 14d, 20d, 50d, and 200d.
    Flags out-of-range RSI values, excessive adjacent horizon jumps, extreme
    vs-SPY spreads, and signal contradictions.
    """
    if df.empty:
        flagged_empty = df.copy()
        flagged_empty["flag_reason"] = pd.Series(dtype="object")
        return df.copy(), flagged_empty

    out = df.copy()
    reasons = pd.Series([""] * len(out), index=out.index, dtype="object")
    parsed_rsi: dict[str, pd.Series] = {}

    def flag(mask: pd.Series, msg: str) -> None:
        nonlocal reasons
        mask = mask.fillna(False)
        cur = reasons[mask]
        reasons.loc[mask] = np.where(cur == "", msg, cur + "; " + msg)

    horizons = [
        ("14d", ["rsi_14d", "rsi 14d", "rsi14", "rsi", "value"], ["rsi", "14"], ["vs_spy", "vs spy"], ["signal"]),
        ("20d", ["rsi_20d", "rsi 20d", "rsi20"], ["rsi", "20"], ["vs_spy_(20d)", "vs spy (20d)"], ["signal_(20d)", "signal (20d)"]),
        ("50d", ["rsi_50d", "rsi 50d", "rsi50"], ["rsi", "50"], ["vs_spy_(50d)", "vs spy (50d)"], ["signal_(50d)", "signal (50d)"]),
        ("200d", ["rsi_200d", "rsi 200d", "rsi200"], ["rsi", "200"], ["vs_spy_(200d)", "vs spy (200d)"], ["signal_(200d)", "signal (200d)"]),
    ]

    for label, r_cands, r_subs, spy_cands, sig_cands in horizons:
        r_col = _find_col(out, r_cands, r_subs if label != "14d" else None)
        if r_col is None:
            continue

        r = pd.to_numeric(
            out[r_col].astype(str).str.replace("%", "", regex=False).str.strip(),
            errors="coerce",
        )
        parsed_rsi[label] = r
        flag(r.isna(), f"missing/non-numeric {r_col}")
        flag(r.notna() & ((r < 0.0) | (r > 100.0)), f"{r_col} outside [0, 100]")

        spy_col = _find_col(out, spy_cands)
        if spy_col is not None:
            spy = pd.to_numeric(
                out[spy_col].astype(str).str.replace("%", "", regex=False).str.strip(),
                errors="coerce",
            )
            flag(spy.notna() & (spy.abs() > max_abs_vs_spy), f"|{spy_col}| > {max_abs_vs_spy}")

        sig_col = _find_col(out, sig_cands)
        if sig_col is not None:
            sig = out[sig_col].astype(str).str.strip().str.lower()
            flag(r.notna() & (r < oversold_max) & (sig == "above"), f"{r_col} < {oversold_max} marked 'Above'")
            flag(r.notna() & (r > overbought_min) & (sig == "below"), f"{r_col} > {overbought_min} marked 'Below'")

    ordered = ["14d", "20d", "50d", "200d"]
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        if a in parsed_rsi and b in parsed_rsi:
            va, vb = parsed_rsi[a], parsed_rsi[b]
            valid_pair = (
                va.notna() & vb.notna()
                & (va >= 0.0) & (va <= 100.0)
                & (vb >= 0.0) & (vb <= 100.0)
            )
            jump = (va - vb).abs()
            flag(valid_pair & (jump > max_adj_jump), f"|{a} - {b}| > {max_adj_jump}")

    flagged_mask = reasons != ""
    flagged_df = out[flagged_mask].copy()
    flagged_df["flag_reason"] = reasons[flagged_mask]
    valid_df = out[~flagged_mask].copy()
    return valid_df, flagged_df


def load_rsi_candidates_with_audit(
    json_path: str | Path,
    oversold_max: float = 30.0,
    overbought_min: float = 70.0,
    max_adj_jump: float = 40.0,
    max_abs_vs_spy: float = 80.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load RSI JSON rows, run sanity checks, and return extreme candidates + flagged rows."""
    path = _resolve_rsi_json_path(json_path)
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"RSI input JSON file not found: {json_path} "
            "(searched working directory, script directory, and data folders)"
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("rows", raw if isinstance(raw, list) else [])
    if not rows:
        empty_flagged = pd.DataFrame(columns=["flag_reason"])
        return pd.DataFrame(columns=["ticker", "rsi", "signal"]), empty_flagged

    raw_df = pd.DataFrame(rows)
    ticker_col = _find_col(raw_df, ["ticker", "symbol"])
    if ticker_col is None:
        raise ValueError(f"Could not find ticker column in {path}: {list(raw_df.columns)}")

    valid_df, flagged_df = filter_sane_rsi_rows(
        raw_df,
        max_adj_jump=max_adj_jump,
        max_abs_vs_spy=max_abs_vs_spy,
        oversold_max=oversold_max,
        overbought_min=overbought_min,
    )

    if valid_df.empty:
        return pd.DataFrame(columns=["ticker", "rsi", "signal"]), flagged_df

    rsi_col = _find_col(valid_df, ["rsi_14d", "rsi 14d", "rsi14", "rsi_20d", "rsi 20d", "rsi", "value"], ["rsi"])
    if rsi_col is None:
        raise ValueError(f"Could not find RSI column in {path}: {list(valid_df.columns)}")

    signal_col = _find_col(valid_df, ["signal"])

    out = pd.DataFrame({
        "ticker": valid_df[ticker_col].astype(str).str.strip().str.upper(),
        "rsi": pd.to_numeric(
            valid_df[rsi_col].astype(str).str.replace("%", "", regex=False).str.strip(),
            errors="coerce",
        ),
    })
    if signal_col is not None:
        out["raw_signal"] = valid_df[signal_col].astype(str).str.strip().str.lower()

    out = out.dropna(subset=["ticker", "rsi"])
    out = out[out["ticker"] != ""]

    out["signal"] = "neutral"
    out.loc[out["rsi"] < oversold_max, "signal"] = "oversold"
    out.loc[out["rsi"] > overbought_min, "signal"] = "overbought"

    if "raw_signal" in out.columns:
        out.loc[(out["signal"] == "neutral") & (out["raw_signal"] == "oversold"), "signal"] = "oversold"
        out.loc[(out["signal"] == "neutral") & (out["raw_signal"] == "overbought"), "signal"] = "overbought"

    candidates = out[out["signal"] != "neutral"][["ticker", "rsi", "signal"]].copy()
    return candidates, flagged_df


def load_rsi_candidates(
    json_path: str | Path,
    oversold_max: float = 30.0,
    overbought_min: float = 70.0,
) -> pd.DataFrame:
    """Return only valid extreme RSI candidates."""
    candidates, _ = load_rsi_candidates_with_audit(
        json_path=json_path,
        oversold_max=oversold_max,
        overbought_min=overbought_min,
    )
    return candidates


def get_sector(ticker_obj: yf.Ticker) -> str:
    """Fetch GICS sector from yfinance info with safe fallback."""
    try:
        info = ticker_obj.info or {}
        return info.get("sector") or "Unknown"
    except Exception:
        return "Unknown"


def _to_float_or_none(val: Any) -> float | None:
    """Convert numeric values to clean Python floats, mapping NaN/inf to None."""
    if val is None:
        return None
    num = pd.to_numeric(val, errors="coerce")
    if pd.isna(num) or np.isinf(num):
        return None
    return float(num)


def _to_int_or_none(val: Any) -> int | None:
    """Convert numeric values to clean Python ints, mapping NaN/inf to None."""
    if val is None:
        return None
    num = pd.to_numeric(val, errors="coerce")
    if pd.isna(num) or np.isinf(num):
        return None
    return int(num)


def fetch_option_rows(
    candidates_df: pd.DataFrame,
    max_expirations: int = 2,
    near_spot_pct: float = 0.08,
    top_strikes_per_side: int = 5,
) -> pd.DataFrame:
    """Fetch near-the-money calls and puts for filtered tickers."""
    expected_cols = [
        "sector",
        "ticker",
        "signal",
        "rsi",
        "spotPrice",
        "expiration",
        "type",
        "strike",
        "lastPrice",
        "bid",
        "ask",
        "volume",
        "openInterest",
        "impliedVolatility",
    ]
    if candidates_df.empty:
        return pd.DataFrame(columns=expected_cols)

    records: list[dict[str, Any]] = []

    for row in candidates_df.itertuples(index=False):
        sym = str(row.ticker).strip().upper()
        tkr = yf.Ticker(sym)
        sector = get_sector(tkr)

        try:
            expirations = list(tkr.options or [])
        except Exception:
            expirations = []
        if not expirations:
            continue

        spot: float | None = None
        try:
            hist = tkr.history(period="5d")
            if not hist.empty:
                spot = float(hist["Close"].iloc[-1])
        except Exception:
            spot = None

        for exp in expirations[:max_expirations]:
            exp_str = str(exp)
            try:
                chain = tkr.option_chain(exp_str)
            except Exception:
                continue

            for opt_type, opt_df in [("call", chain.calls), ("put", chain.puts)]:
                if opt_df is None or opt_df.empty:
                    continue
                sub = opt_df.copy()
                if spot is not None and "strike" in sub.columns:
                    low_k = spot * (1.0 - near_spot_pct)
                    high_k = spot * (1.0 + near_spot_pct)
                    sub = sub[(sub["strike"] >= low_k) & (sub["strike"] <= high_k)]

                for r in sub.head(top_strikes_per_side).itertuples():
                    records.append({
                        "sector": sector,
                        "ticker": sym,
                        "signal": str(row.signal),
                        "rsi": round(float(row.rsi), 4),
                        "spotPrice": round(spot, 4) if spot is not None else None,
                        "expiration": exp_str,
                        "type": opt_type,
                        "strike": _to_float_or_none(getattr(r, "strike", None)),
                        "lastPrice": _to_float_or_none(getattr(r, "lastPrice", None)),
                        "bid": _to_float_or_none(getattr(r, "bid", None)),
                        "ask": _to_float_or_none(getattr(r, "ask", None)),
                        "volume": _to_int_or_none(getattr(r, "volume", None)),
                        "openInterest": _to_int_or_none(getattr(r, "openInterest", None)),
                        "impliedVolatility": _to_float_or_none(getattr(r, "impliedVolatility", None)),
                    })

    if not records:
        return pd.DataFrame(columns=expected_cols)

    return pd.DataFrame(records, columns=expected_cols)


def add_option_spread_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add midpoint, dollar bid-ask spread, and spread % metrics per option row."""
    out = df.copy()
    for col in ["midPrice", "spread", "spreadPctMid", "spreadPctAsk"]:
        if col not in out.columns:
            out[col] = pd.Series(dtype="float64")

    if out.empty:
        return out

    bid = pd.to_numeric(out.get("bid"), errors="coerce")
    ask = pd.to_numeric(out.get("ask"), errors="coerce")

    valid_quotes = bid.notna() & ask.notna() & (bid >= 0.0) & (ask > 0.0) & (ask >= bid)
    mid = np.where(valid_quotes, (bid + ask) / 2.0, np.nan)
    spread = np.where(valid_quotes, ask - bid, np.nan)
    spread_pct_mid = np.where(
        valid_quotes & (mid > 0.0),
        ((ask - bid) / mid) * 100.0,
        np.nan,
    )
    spread_pct_ask = np.where(
        valid_quotes & (ask > 0.0),
        ((ask - bid) / ask) * 100.0,
        np.nan,
    )

    out["midPrice"] = np.round(mid, 4)
    out["spread"] = np.round(spread, 4)
    out["spreadPctMid"] = np.round(spread_pct_mid, 2)
    out["spreadPctAsk"] = np.round(spread_pct_ask, 2)
    return out


def build_ticker_spread_summary(options_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Summarize option bid-ask spreads per ticker for quick JSON inspection."""
    if options_df.empty or "ticker" not in options_df.columns:
        return {}

    summary: dict[str, dict[str, Any]] = {}
    for sym, grp in options_df.groupby("ticker", sort=True):
        spreads = pd.to_numeric(grp.get("spread"), errors="coerce").dropna()
        pcts = pd.to_numeric(grp.get("spreadPctMid"), errors="coerce").dropna()
        sector_val = (
            grp["sector"].dropna().iloc[0]
            if "sector" in grp.columns and not grp["sector"].dropna().empty
            else "Unknown"
        )
        expirations = (
            sorted({str(x) for x in grp["expiration"].dropna()})
            if "expiration" in grp.columns
            else []
        )

        summary[str(sym)] = {
            "sector": str(sector_val),
            "expirations": expirations,
            "contracts": int(len(grp)),
            "valid_quote_contracts": int(len(spreads)),
            "avg_spread": round(float(spreads.mean()), 4) if not spreads.empty else None,
            "median_spread": round(float(spreads.median()), 4) if not spreads.empty else None,
            "min_spread": round(float(spreads.min()), 4) if not spreads.empty else None,
            "avg_spread_pct_mid": round(float(pcts.mean()), 2) if not pcts.empty else None,
        }
    return summary


def build_by_sector_structure(options_df: pd.DataFrame) -> dict[str, dict[str, dict[str, Any]]]:
    """Group option contracts hierarchically by sector -> ticker -> contracts."""
    if options_df.empty:
        return {}

    clean_df = options_df.astype(object).where(pd.notna(options_df), None)
    grouped: dict[str, dict[str, dict[str, Any]]] = {}

    for _, r in clean_df.iterrows():
        sector = str(r.get("sector") or "Unknown")
        ticker = str(r.get("ticker") or "UNKNOWN")

        sector_bucket = grouped.setdefault(sector, {})
        ticker_bucket = sector_bucket.setdefault(
            ticker,
            {
                "signal": r.get("signal"),
                "rsi": r.get("rsi"),
                "spotPrice": r.get("spotPrice"),
                "contracts": [],
            },
        )
        ticker_bucket["contracts"].append({
            "expiration": r.get("expiration"),
            "type": r.get("type"),
            "strike": r.get("strike"),
            "lastPrice": r.get("lastPrice"),
            "bid": r.get("bid"),
            "ask": r.get("ask"),
            "midPrice": r.get("midPrice"),
            "spread": r.get("spread"),
            "spreadPctMid": r.get("spreadPctMid"),
            "spreadPctAsk": r.get("spreadPctAsk"),
            "volume": r.get("volume"),
            "openInterest": r.get("openInterest"),
            "impliedVolatility": r.get("impliedVolatility"),
        })

    return grouped


def _df_to_clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe dicts with NaN/NaT mapped to None."""
    if df.empty:
        return []
    clean = df.astype(object).where(pd.notna(df), None)
    return clean.to_dict(orient="records")


def build_full_output_json_payload(
    options_df: pd.DataFrame,
    source_rsi_file: str | Path,
    output_json_path: str | Path,
    flagged_rsi_df: pd.DataFrame | None = None,
    oversold_max: float = 30.0,
    overbought_min: float = 70.0,
    max_expirations: int = 2,
    near_spot_pct: float = 0.08,
    top_strikes_per_side: int = 5,
    run_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable payload containing the entire output of the script."""
    now_iso = datetime.now(timezone.utc).astimezone().isoformat()
    as_of_date = now_iso[:10]

    rows = _df_to_clean_records(options_df)
    flagged_rows = _df_to_clean_records(flagged_rsi_df) if flagged_rsi_df is not None else []
    spread_by_ticker = build_ticker_spread_summary(options_df)
    by_sector = build_by_sector_structure(options_df)

    oversold_count = sum(1 for r in rows if r.get("signal") == "oversold")
    overbought_count = sum(1 for r in rows if r.get("signal") == "overbought")
    unique_tickers = sorted({str(r["ticker"]) for r in rows if r.get("ticker")})
    unique_sectors = sorted({str(r["sector"]) for r in rows if r.get("sector")})

    payload: dict[str, Any] = {
        "as_of": as_of_date,
        "computed_at": now_iso,
        "output_format": "json",
        "source_script": Path(__file__).name if "__file__" in globals() else "fetch_rsi_options_by_sector_7.py",
        "source_rsi_file": str(source_rsi_file),
        "output_json": str(output_json_path),
        "thresholds": {
            "oversold_max": float(oversold_max),
            "overbought_min": float(overbought_min),
        },
        "option_query_defaults": {
            "max_expirations": int(max_expirations),
            "near_spot_pct": float(near_spot_pct),
            "top_strikes_per_side": int(top_strikes_per_side),
        },
        "summary": {
            "row_count": len(rows),
            "unique_sectors": len(unique_sectors),
            "sectors": unique_sectors,
            "unique_tickers": len(unique_tickers),
            "tickers": unique_tickers,
            "oversold_rows": oversold_count,
            "overbought_rows": overbought_count,
            "flagged_rsi_rows": len(flagged_rows),
        },
        "spread_by_ticker": spread_by_ticker,
        "by_sector": by_sector,
        "flagged_rsi_rows": flagged_rows,
        "rows": rows,
    }
    if run_status is not None:
        payload["run_status"] = run_status
    return payload


def save_full_output_to_json(
    options_df: pd.DataFrame,
    output_json_path: str | Path,
    source_rsi_file: str | Path,
    flagged_rsi_df: pd.DataFrame | None = None,
    oversold_max: float = 30.0,
    overbought_min: float = 70.0,
    max_expirations: int = 2,
    near_spot_pct: float = 0.08,
    top_strikes_per_side: int = 5,
    run_status: dict[str, Any] | None = None,
) -> Path:
    """Write the entire run output into a strictly valid JSON file."""
    out_path = Path(output_json_path)
    if out_path.suffix.lower() != ".json":
        out_path = out_path.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = build_full_output_json_payload(
        options_df=options_df,
        source_rsi_file=source_rsi_file,
        output_json_path=out_path,
        flagged_rsi_df=flagged_rsi_df,
        oversold_max=oversold_max,
        overbought_min=overbought_min,
        max_expirations=max_expirations,
        near_spot_pct=near_spot_pct,
        top_strikes_per_side=top_strikes_per_side,
        run_status=run_status,
    )
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load RSI candidates, fetch near-the-money options by sector, and save full output to JSON."
    )
    parser.add_argument("--rsi-file", default=DEFAULT_RSI_FILE, help="Input RSI JSON path.")
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON, help="Output JSON file path.")
    parser.add_argument("--oversold-max", type=float, default=30.0, help="Oversold RSI upper threshold.")
    parser.add_argument("--overbought-min", type=float, default=70.0, help="Overbought RSI lower threshold.")
    parser.add_argument("--max-expirations", type=int, default=2, help="Number of nearest expirations.")
    parser.add_argument("--near-spot-pct", type=float, default=0.08, help="Spot strike band (+/- decimal).")
    parser.add_argument("--top-strikes", type=int, default=5, help="Max rows kept per option side/expiration.")
    parser.add_argument("--max-adj-jump", type=float, default=40.0, help="Max allowed jump across RSI horizons.")
    parser.add_argument("--max-abs-vs-spy", type=float, default=80.0, help="Max allowed |vs SPY| value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filtered, flagged_df = load_rsi_candidates_with_audit(
        json_path=args.rsi_file,
        oversold_max=args.oversold_max,
        overbought_min=args.overbought_min,
        max_adj_jump=args.max_adj_jump,
        max_abs_vs_spy=args.max_abs_vs_spy,
    )

    options_df = fetch_option_rows(
        candidates_df=filtered,
        max_expirations=args.max_expirations,
        near_spot_pct=args.near_spot_pct,
        top_strikes_per_side=args.top_strikes,
    )
    options_df = add_option_spread_columns(options_df)

    if not options_df.empty:
        options_df = options_df.sort_values(
            ["sector", "signal", "ticker", "expiration", "type", "strike"]
        ).reset_index(drop=True)

    out_path = Path(args.output_json)
    if out_path.suffix.lower() != ".json":
        out_path = out_path.with_suffix(".json")

    status = {
        "status": "ok",
        "output_json": str(out_path),
        "rows_exported": int(len(options_df)),
        "flagged_rsi_rows": int(len(flagged_df)),
    }

    saved_json = save_full_output_to_json(
        options_df=options_df,
        output_json_path=out_path,
        source_rsi_file=args.rsi_file,
        flagged_rsi_df=flagged_df,
        oversold_max=args.oversold_max,
        overbought_min=args.overbought_min,
        max_expirations=args.max_expirations,
        near_spot_pct=args.near_spot_pct,
        top_strikes_per_side=args.top_strikes,
        run_status=status,
    )

    status["output_json"] = str(saved_json)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()