"""
options_spread.py — Fetch and evaluate SPY (and optional RSI-filtered ticker)
options spread, liquidity, IV vs. realized volatility, and skew metrics.

Setup & Standalone Test in VS Code:
  1. Ensure packages are installed:
       pip install yfinance pandas numpy
  2. Run standalone to generate Parsed_Data/spy_options_spread.json:
       python Code_Modules/Data/options_spread.py
  3. Troubleshooting:
       - If bid/ask spreads show as None after market hours or on illiquid tickers,
         check the returned `flags` list for quote or open-interest warnings.
       - Ensure `config.py` (if used) defines `Parsed_Data.DIR`; otherwise the script
         defaults to `<project_root>/Parsed_Data`.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import config
    from config import Parsed_Data
except ImportError:
    config = None
    Parsed_Data = None


def _default_output_path(filename: str = "spy_options_spread.json") -> Path:
    if Parsed_Data is not None and hasattr(Parsed_Data, "DIR"):
        out_dir = Path(Parsed_Data.DIR)
    else:
        out_dir = Path(__file__).resolve().parents[2] / "Parsed_Data"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / filename


def load_spy_options_spread_payload(
    input_path: Path | None = None,
) -> dict[str, Any]:
    """Load the cached options spread JSON payload if it exists and is valid."""
    target_path = input_path or _default_output_path("spy_options_spread.json")
    if not target_path.exists():
        return {}
    try:
        data = json.loads(target_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _safe_float(val: Any, decimals: int = 4) -> float | None:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, decimals)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return 0
        return int(round(f))
    except (TypeError, ValueError):
        return 0


def _compute_realized_vol_pct(closes: pd.Series, window: int = 20) -> float | None:
    s = pd.to_numeric(closes, errors="coerce").dropna()
    if len(s) < window + 1:
        return None
    log_rets = np.log(s / s.shift(1)).dropna()
    if len(log_rets) < window:
        return None
    ann_vol = float(log_rets.tail(window).std(ddof=1) * np.sqrt(252) * 100.0)
    return _safe_float(ann_vol, decimals=2)


def _select_target_expiration(
    expirations: tuple[str, ...] | list[str],
    min_dte: int = 14,
    max_dte: int = 45,
    target_dte: int = 25,
) -> tuple[str | None, int | None]:
    today = datetime.now(timezone.utc).date()
    candidates: list[tuple[int, str]] = []

    for exp_str in expirations:
        try:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        dte = (exp_dt - today).days
        if dte >= 1:
            candidates.append((dte, exp_str))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: item[0])

    # Prefer expirations inside [min_dte, max_dte], closest to target_dte
    in_band = [c for c in candidates if min_dte <= c[0] <= max_dte]
    if in_band:
        best_dte, best_exp = min(in_band, key=lambda c: abs(c[0] - target_dte))
        return best_exp, best_dte

    # Fallback: first expiration >= min_dte, otherwise longest available < min_dte
    above_min = [c for c in candidates if c[0] >= min_dte]
    if above_min:
        return above_min[0][1], above_min[0][0]
    return candidates[-1][1], candidates[-1][0]


def _summarize_contract(row: pd.Series) -> dict[str, Any]:
    strike = _safe_float(row.get("strike"), decimals=2)
    bid = _safe_float(row.get("bid"), decimals=4)
    ask = _safe_float(row.get("ask"), decimals=4)
    last_price = _safe_float(row.get("lastPrice"), decimals=4)
    iv_raw = _safe_float(row.get("impliedVolatility"), decimals=6)
    volume = _safe_int(row.get("volume"))
    open_interest = _safe_int(row.get("openInterest"))

    mid = None
    spread_dollar = None
    spread_pct = None
    if bid is not None and ask is not None and ask >= bid and (bid + ask) > 0:
        mid = round((bid + ask) / 2.0, 4)
        spread_dollar = round(ask - bid, 4)
        spread_pct = round((spread_dollar / mid) * 100.0, 2) if mid > 0 else None

    iv_pct = round(iv_raw * 100.0, 2) if iv_raw is not None else None

    return {
        "contract_symbol": str(row.get("contractSymbol") or ""),
        "strike": strike,
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "last_price": last_price,
        "spread_dollar": spread_dollar,
        "spread_pct": spread_pct,
        "iv_pct": iv_pct,
        "volume": volume,
        "open_interest": open_interest,
    }


def _extract_iv_at_strike(
    df_side: pd.DataFrame,
    strike: float,
) -> float | None:
    iv_series = df_side.loc[df_side["strike"] == strike, "impliedVolatility"].dropna()
    if iv_series.empty:
        return None
    return _safe_float(iv_series.iloc[0], decimals=6)


def fetch_ticker_options_spread(
    ticker: str = "SPY",
    min_dte: int = 14,
    max_dte: int = 45,
    max_spread_pct: float = 5.0,
    min_atm_oi: int = 500,
    max_iv_hv_spread_pts: float = 12.0,
) -> dict[str, Any]:
    """
    Fetch front-month liquid option chain metrics for a single ticker (default: SPY)
    and evaluate spread tightness, open interest, IV-HV spread, and skew.
    """
    sym = str(ticker or "SPY").strip().upper()
    yf_sym = sym.replace(".", "-")
    tkr_obj = yf.Ticker(yf_sym)

    hist = tkr_obj.history(period="3mo", interval="1d", auto_adjust=True)
    if hist is None or hist.empty or "Close" not in hist.columns:
        return {
            "ticker": sym,
            "status": "ERROR",
            "error": f"No underlying price history returned for {yf_sym}.",
        }

    closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
    if closes.empty:
        return {
            "ticker": sym,
            "status": "ERROR",
            "error": f"No valid close prices in history for {yf_sym}.",
        }

    spot_price = float(closes.iloc[-1])
    as_of_date = pd.Timestamp(closes.index[-1]).strftime("%Y-%m-%d")
    hv_20d_pct = _compute_realized_vol_pct(closes, window=20)

    expirations = list(getattr(tkr_obj, "options", []) or [])
    if not expirations:
        return {
            "ticker": sym,
            "as_of_date": as_of_date,
            "spot_price": round(spot_price, 2),
            "status": "ERROR",
            "error": f"No option expirations available for {yf_sym}.",
        }

    target_exp, dte = _select_target_expiration(
        expirations, min_dte=min_dte, max_dte=max_dte
    )
    if not target_exp:
        return {
            "ticker": sym,
            "as_of_date": as_of_date,
            "spot_price": round(spot_price, 2),
            "status": "ERROR",
            "error": "No valid future expiration found.",
        }

    chain = tkr_obj.option_chain(target_exp)
    calls_df = chain.calls.copy() if chain.calls is not None else pd.DataFrame()
    puts_df = chain.puts.copy() if chain.puts is not None else pd.DataFrame()

    if calls_df.empty or puts_df.empty:
        return {
            "ticker": sym,
            "as_of_date": as_of_date,
            "spot_price": round(spot_price, 2),
            "expiration": target_exp,
            "dte": dte,
            "status": "ERROR",
            "error": f"Empty calls or puts table for expiration {target_exp}.",
        }

    for df_side in (calls_df, puts_df):
        df_side["strike"] = pd.to_numeric(df_side["strike"], errors="coerce")
        df_side["bid"] = pd.to_numeric(df_side["bid"], errors="coerce")
        df_side["ask"] = pd.to_numeric(df_side["ask"], errors="coerce")
        df_side["impliedVolatility"] = pd.to_numeric(
            df_side["impliedVolatility"], errors="coerce"
        )

    common_strikes = sorted(
        set(calls_df["strike"].dropna()).intersection(set(puts_df["strike"].dropna()))
    )
    if not common_strikes:
        return {
            "ticker": sym,
            "as_of_date": as_of_date,
            "spot_price": round(spot_price, 2),
            "expiration": target_exp,
            "dte": dte,
            "status": "ERROR",
            "error": "No overlapping call/put strikes found.",
        }

    atm_strike = min(common_strikes, key=lambda k: abs(k - spot_price))
    atm_call_row = calls_df[calls_df["strike"] == atm_strike].iloc[0]
    atm_put_row = puts_df[puts_df["strike"] == atm_strike].iloc[0]

    atm_call = _summarize_contract(atm_call_row)
    atm_put = _summarize_contract(atm_put_row)

    spread_vals = [
        v for v in (atm_call["spread_pct"], atm_put["spread_pct"]) if v is not None
    ]
    avg_atm_spread_pct = round(float(np.mean(spread_vals)), 2) if spread_vals else None

    iv_vals = [v for v in (atm_call["iv_pct"], atm_put["iv_pct"]) if v is not None]
    avg_atm_iv_pct = round(float(np.mean(iv_vals)), 2) if iv_vals else None

    iv_hv_spread_pts = (
        round(avg_atm_iv_pct - hv_20d_pct, 2)
        if (avg_atm_iv_pct is not None and hv_20d_pct is not None)
        else None
    )

    straddle_mid = None
    expected_move_pct = None
    if atm_call["mid"] is not None and atm_put["mid"] is not None:
        straddle_mid = round(atm_call["mid"] + atm_put["mid"], 2)
        expected_move_pct = round((straddle_mid / spot_price) * 100.0, 2)

    band_low, band_high = spot_price * 0.95, spot_price * 1.05
    near_calls = calls_df[
        (calls_df["strike"] >= band_low) & (calls_df["strike"] <= band_high)
    ]
    near_puts = puts_df[
        (puts_df["strike"] >= band_low) & (puts_df["strike"] <= band_high)
    ]

    near_call_vol = _safe_int(near_calls["volume"].fillna(0).sum())
    near_put_vol = _safe_int(near_puts["volume"].fillna(0).sum())
    near_call_oi = _safe_int(near_calls["openInterest"].fillna(0).sum())
    near_put_oi = _safe_int(near_puts["openInterest"].fillna(0).sum())
    put_call_oi_ratio = (
        round(near_put_oi / near_call_oi, 3) if near_call_oi > 0 else None
    )

    otm_put_strike = min(common_strikes, key=lambda k: abs(k - spot_price * 0.97))
    otm_call_strike = min(common_strikes, key=lambda k: abs(k - spot_price * 1.03))
    otm_put_iv = _extract_iv_at_strike(puts_df, otm_put_strike)
    otm_call_iv = _extract_iv_at_strike(calls_df, otm_call_strike)
    put_call_skew_pts = (
        round((otm_put_iv - otm_call_iv) * 100.0, 2)
        if (otm_put_iv is not None and otm_call_iv is not None)
        else None
    )

    flags: list[str] = []
    atm_total_oi = atm_call["open_interest"] + atm_put["open_interest"]
    if avg_atm_spread_pct is None:
        flags.append("Missing valid ATM bid/ask quotes (market closed or zero bid)")
    elif avg_atm_spread_pct > max_spread_pct:
        flags.append(
            f"Wide ATM bid-ask spread ({avg_atm_spread_pct:.2f}% > {max_spread_pct:.2f}%)"
        )
    if atm_total_oi < min_atm_oi:
        flags.append(f"Low ATM open interest ({atm_total_oi} < {min_atm_oi})")
    if iv_hv_spread_pts is not None and iv_hv_spread_pts > max_iv_hv_spread_pts:
        flags.append(
            f"Elevated IV-HV spread (+{iv_hv_spread_pts:.2f} pts > +{max_iv_hv_spread_pts:.2f} pts)"
        )

    verdict = "PASS" if not flags else "WATCH"

    return {
        "ticker": sym,
        "status": "OK",
        "as_of_date": as_of_date,
        "spot_price": round(spot_price, 2),
        "expiration": target_exp,
        "dte": dte,
        "atm_strike": round(float(atm_strike), 2),
        "atm_call": atm_call,
        "atm_put": atm_put,
        "summary": {
            "avg_atm_spread_pct": avg_atm_spread_pct,
            "avg_atm_iv_pct": avg_atm_iv_pct,
            "hv_20d_pct": hv_20d_pct,
            "iv_hv_spread_pts": iv_hv_spread_pts,
            "atm_straddle_mid": straddle_mid,
            "expected_move_pct": expected_move_pct,
            "atm_total_oi": atm_total_oi,
            "near_atm_call_vol": near_call_vol,
            "near_atm_put_vol": near_put_vol,
            "near_atm_call_oi": near_call_oi,
            "near_atm_put_oi": near_put_oi,
            "put_call_oi_ratio": put_call_oi_ratio,
            "put_call_skew_pts": put_call_skew_pts,
        },
        "verdict": verdict,
        "flags": flags,
    }


def build_spy_options_spread_payload(
    extra_tickers: list[str] | None = None,
    output_path: Path | None = None,
    min_dte: int = 14,
    max_dte: int = 45,
) -> dict[str, Any]:
    """
    Build timestamped JSON payload starting with SPY and optionally any RSI-filtered tickers.
    """
    out_file = output_path or _default_output_path("spy_options_spread.json")
    spy_result = fetch_ticker_options_spread(
        ticker="SPY",
        min_dte=min_dte,
        max_dte=max_dte,
    )

    tickers_map: dict[str, Any] = {"SPY": spy_result}
    for raw_tkr in extra_tickers or []:
        tkr = str(raw_tkr or "").strip().upper()
        if tkr and tkr not in tickers_map:
            tickers_map[tkr] = fetch_ticker_options_spread(
                ticker=tkr,
                min_dte=min_dte,
                max_dte=max_dte,
            )

    payload = {
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "date": spy_result.get("as_of_date") or datetime.now().strftime("%Y-%m-%d"),
        "primary_ticker": "SPY",
        "params": {
            "min_dte": min_dte,
            "max_dte": max_dte,
        },
        "spy": spy_result,
        "by_ticker": tickers_map,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = build_spy_options_spread_payload()
    spy_info = result.get("spy", {})
    summary = spy_info.get("summary", {})
    print(f"Saved Parsed_Data/spy_options_spread.json | computed_at={result['computed_at']}")
    print(
        f"SPY Spot: ${spy_info.get('spot_price')} | Exp: {spy_info.get('expiration')} ({spy_info.get('dte')} DTE) | "
        f"ATM Spread: {summary.get('avg_atm_spread_pct')}% | ATM IV: {summary.get('avg_atm_iv_pct')}% | "
        f"20d HV: {summary.get('hv_20d_pct')}% | IV-HV: {summary.get('iv_hv_spread_pts')} pts | "
        f"Expected Move: ±{summary.get('expected_move_pct')}% | Verdict: {spy_info.get('verdict')}"
    )