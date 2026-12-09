"""
macro_context.py — Phase 2: Macro Context, Numeric Signals & ETF Top-10 Stock Filtering.

Normalizes macro regime state, Gate 1 veto checks (CP1 BAA-10Y credit spread,
CP2 initial jobless claims), Gate 0/2 indicators, quarterly S&P 500 profit
margins, and S&P 500 Breadth RSI across 14d, 20d, 50d, and 200d horizons into
a structured `macro_context` dictionary, then scopes and interprets candidate
rows/tickers strictly within the stock universe defined in `etf_top10.json`.

Setup & Troubleshooting:
  1. Save this module at `Code_Modules/Logic/macro_context.py`.
  2. Requires `numpy` and `pandas` in your active Python environment
     (`pip install numpy pandas`).
  3. Can accept `etf_top10` as a file path to `etf_top10.json`, a parsed JSON
     `dict` (containing `unique_tickers` and/or `rows`), a `pd.DataFrame`,
     or a list/set of tickers. If `etf_top10` is omitted, it can auto-load
     `etf_top10.json` from common project paths if present.
  4. Safe against missing keys, `None`, `pd.NA`/NaN values, and empty
     DataFrames; never raises `KeyError` or `TypeError` on partial inputs.
  5. If `gate1_veto.vetoed` is `True` and no explicit `regime_override` or
     `signals["regime"]` is provided, `active_regime` automatically elevates to
     `"high_stress"`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VALID_REGIMES: tuple[str, ...] = ("risk_on", "cautious", "elevated", "high_stress")
RSI_HORIZONS: tuple[str, ...] = ("14d", "20d", "50d", "200d")

REGIME_ALIASES: dict[str, str] = {
    "risk_on": "risk_on",
    "risk-on": "risk_on",
    "riskon": "risk_on",
    "bull": "risk_on",
    "bullish": "risk_on",
    "expansion": "risk_on",
    "cautious": "cautious",
    "neutral": "cautious",
    "transition": "cautious",
    "elevated": "elevated",
    "warning": "elevated",
    "defensive": "elevated",
    "high_stress": "high_stress",
    "high-stress": "high_stress",
    "highstress": "high_stress",
    "stress": "high_stress",
    "crisis": "high_stress",
    "bear": "high_stress",
    "veto": "high_stress",
}

_TICKER_KEYS: tuple[str, ...] = (
    "ticker",
    "Ticker",
    "symbol",
    "Symbol",
    "etf",
    "ETF",
    "holding",
    "Holding",
)
_INVALID_TICKER_TOKENS: set[str] = {"", "NAN", "NONE", "NULL", "NAT", "<NA>"}

_DEFAULT_ETF_TOP10_PATHS: tuple[Path, ...] = (
    Path("etf_top10.json"),
    Path("data/etf_top10.json"),
    Path("Code_Modules/Data/etf_top10.json"),
    Path(__file__).resolve().parents[2] / "etf_top10.json"
    if len(Path(__file__).resolve().parents) > 2
    else Path("etf_top10.json"),
)


def _is_missing(val: Any) -> bool:
    """Return True if a scalar/array value is None, NaN, or pd.NA."""
    if val is None:
        return True
    if isinstance(val, (dict, list, tuple, set, pd.DataFrame, pd.Series, np.ndarray)):
        return False
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _to_float(val: Any) -> float | None:
    """Convert a scalar value to a finite float, or None if invalid/missing."""
    if isinstance(val, bool) or _is_missing(val):
        return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _clean_str(val: Any) -> str | None:
    """Return a stripped non-empty string or None."""
    if _is_missing(val) or isinstance(val, (dict, list, tuple, set, pd.DataFrame, pd.Series)):
        return None
    text = str(val).strip()
    return text if text else None


def _clean_ticker(raw: Any) -> str:
    """Normalize ticker symbols consistently (uppercase, trimmed, '.' -> '-')."""
    text = _clean_str(raw)
    if not text:
        return ""
    sym = text.upper()
    if sym in _INVALID_TICKER_TOKENS:
        return ""
    return sym.replace(".", "-")


def _first_present_key(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first non-missing value for any key in `keys`."""
    for key in keys:
        if key in mapping and not _is_missing(mapping[key]):
            return mapping[key]
    return None


def _normalize_regime(raw_regime: Any) -> str:
    """Map raw regime labels or dicts onto VALID_REGIMES."""
    if isinstance(raw_regime, dict):
        raw_regime = _first_present_key(raw_regime, ("regime", "active_regime", "state", "label"))
    text = _clean_str(raw_regime)
    if not text:
        return "cautious"
    key = text.lower().replace(" ", "_")
    if key in REGIME_ALIASES:
        return REGIME_ALIASES[key]
    for token, mapped in REGIME_ALIASES.items():
        if token in key:
            return mapped
    return "cautious"


def load_etf_top10_payload(etf_top10: Any = None) -> dict[str, Any]:
    """
    Normalize `etf_top10` (file path, JSON string, dict, DataFrame, or list of
    tickers) into a standard dictionary containing `unique_tickers`, `rows`,
    and `as_of`.
    """
    if isinstance(etf_top10, (str, Path)):
        p = Path(etf_top10)
        if p.exists() and p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
                if isinstance(loaded, list):
                    return {"unique_tickers": loaded, "rows": []}
            except (OSError, json.JSONDecodeError):
                return {"unique_tickers": [], "rows": []}
        # If a ticker string was passed instead of a path
        sym = _clean_ticker(etf_top10)
        return {"unique_tickers": [sym] if sym else [], "rows": []}

    if etf_top10 is None:
        for candidate_path in _DEFAULT_ETF_TOP10_PATHS:
            if candidate_path.exists() and candidate_path.is_file():
                try:
                    loaded = json.loads(candidate_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        return loaded
                except (OSError, json.JSONDecodeError):
                    continue
        return {"unique_tickers": [], "rows": []}

    if isinstance(etf_top10, dict):
        return etf_top10

    if isinstance(etf_top10, pd.DataFrame):
        if etf_top10.empty:
            return {"unique_tickers": [], "rows": []}
        rows = [
            {str(k): (None if _is_missing(v) else v) for k, v in rec.items()}
            for _, rec in etf_top10.iterrows()
        ]
        col = next((c for c in _TICKER_KEYS if c in etf_top10.columns), None)
        tkrs = etf_top10[col].tolist() if col is not None else []
        return {"unique_tickers": tkrs, "rows": rows}

    if isinstance(etf_top10, (list, tuple, set)):
        return {"unique_tickers": list(etf_top10), "rows": []}

    return {"unique_tickers": [etf_top10], "rows": []}


def _extract_top10_tickers(etf_top10: Any) -> list[str]:
    """
    Extract deduplicated, order-preserved normalized stock tickers from
    `etf_top10.json` payloads (`unique_tickers` and/or `rows`), lists,
    DataFrames, or dicts.
    """
    payload = load_etf_top10_payload(etf_top10)
    tickers: list[str] = []

    def _add(item: Any) -> None:
        sym = _clean_ticker(item)
        if sym and sym not in tickers:
            tickers.append(sym)

    # 1. Prefer explicit `unique_tickers` list from etf_top10.json
    raw_unique = payload.get("unique_tickers")
    if isinstance(raw_unique, (list, tuple, set)):
        for item in raw_unique:
            if isinstance(item, dict):
                _add(_first_present_key(item, _TICKER_KEYS))
            else:
                _add(item)

    # 2. Also collect any additional tickers present in `rows`
    raw_rows = payload.get("rows")
    if isinstance(raw_rows, list):
        for row in raw_rows:
            if isinstance(row, dict):
                _add(_first_present_key(row, ("ticker", "Ticker", "symbol", "Symbol")))

    # 3. Fallback container keys if neither `unique_tickers` nor `rows` populated
    if not tickers:
        for container_key in ("tickers", "top10", "top_10", "holdings", "constituents", "items"):
            nested = payload.get(container_key)
            if isinstance(nested, (list, tuple, set)):
                for sub in nested:
                    if isinstance(sub, dict):
                        _add(_first_present_key(sub, _TICKER_KEYS))
                    else:
                        _add(sub)
                if tickers:
                    break

    return tickers


def _build_etf_stock_metadata(etf_top10: Any) -> dict[str, dict[str, Any]]:
    """
    Aggregate per-stock metadata across `etf_top10.json` constituent rows:
    company name, sector, industry, ETFs where it ranks in the top 10,
    max/mean weight_pct, market_cap, and constituent records.
    """
    payload = load_etf_top10_payload(etf_top10)
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list):
        return {}

    grouped: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        sym = _clean_ticker(_first_present_key(row, ("ticker", "Ticker", "symbol", "Symbol")))
        if not sym:
            continue

        entry = grouped.setdefault(
            sym,
            {
                "ticker": sym,
                "company": None,
                "sector": None,
                "industry": None,
                "market_cap": None,
                "etfs": [],
                "weights_pct": [],
                "etf_records": [],
            },
        )

        company = _clean_str(row.get("company"))
        if company and (
            entry["company"] is None
            or len(company) > len(str(entry["company"]))
        ):
            entry["company"] = company

        sector = _clean_str(row.get("sector"))
        if sector and sector.upper() != "N/A" and not entry["sector"]:
            entry["sector"] = sector

        industry = _clean_str(row.get("industry"))
        if industry and industry.upper() != "N/A" and not entry["industry"]:
            entry["industry"] = industry

        mcap = _to_float(row.get("market_cap"))
        if mcap is not None and mcap > 0 and entry["market_cap"] is None:
            entry["market_cap"] = mcap

        etf_code = _clean_str(row.get("etf"))
        if etf_code and etf_code.upper() not in entry["etfs"]:
            entry["etfs"].append(etf_code.upper())

        weight = _to_float(row.get("weight_pct"))
        if weight is not None:
            entry["weights_pct"].append(weight)

        entry["etf_records"].append(
            {
                "etf": etf_code.upper() if etf_code else None,
                "category": _clean_str(row.get("category")),
                "rank": row.get("rank"),
                "weight_pct": weight,
                "methodology": _clean_str(row.get("methodology")),
            }
        )

    summary: dict[str, dict[str, Any]] = {}
    for sym, info in grouped.items():
        weights = info["weights_pct"]
        summary[sym] = {
            "ticker": sym,
            "company": info["company"],
            "sector": info["sector"],
            "industry": info["industry"],
            "market_cap": info["market_cap"],
            "etf_count": len(info["etfs"]),
            "etfs": info["etfs"],
            "max_weight_pct": round(max(weights), 2) if weights else None,
            "avg_weight_pct": round(float(np.mean(weights)), 2) if weights else None,
            "etf_records": info["etf_records"],
        }
    return summary


def _series_tail_streak(series: pd.Series, positive: bool = True) -> int:
    """Count consecutive trailing non-zero steps moving in the requested direction."""
    diffs = series.diff().dropna().tolist()
    streak = 0
    for delta in reversed(diffs):
        if positive and delta > 0:
            streak += 1
        elif (not positive) and delta < 0:
            streak += 1
        else:
            break
    return streak


def _series_tail_zscore(series: pd.Series, window: int, min_periods: int) -> float | None:
    """Compute the latest rolling Z-score of `series` over `window`."""
    if len(series) < min_periods:
        return None
    roll_mean = series.rolling(window=window, min_periods=min_periods).mean()
    roll_std = series.rolling(window=window, min_periods=min_periods).std(ddof=1)
    last_mean = _to_float(roll_mean.iloc[-1])
    last_std = _to_float(roll_std.iloc[-1])
    last_val = _to_float(series.iloc[-1])
    if last_val is None or last_mean is None or last_std is None or last_std <= 0.0:
        return None
    return (last_val - last_mean) / last_std


def _extract_cp1_baa_spread(
    raw_data: dict[str, Any],
    indicator_statuses: dict[str, Any],
) -> dict[str, Any]:
    """Extract CP1 BAA-10Y credit spread metrics and Gate 1 veto status."""
    baa_payload = raw_data.get("baa10y") if isinstance(raw_data.get("baa10y"), dict) else {}
    cp1_status_obj = (
        indicator_statuses.get("cp1") if isinstance(indicator_statuses.get("cp1"), dict) else {}
    )

    records = baa_payload.get("timeseries") or baa_payload.get("observations") or []
    latest_bps: float | None = None
    prior_bps: float | None = None
    as_of: str | None = _clean_str(baa_payload.get("as_of"))
    widening_streak = 0
    z_score_90d: float | None = None

    if isinstance(records, list) and records:
        df = pd.DataFrame(records)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        val_col = (
            "bps"
            if "bps" in df.columns and df["bps"].notna().any()
            else next((c for c in ("value", "close", "spread") if c in df.columns), None)
        )
        if val_col is not None:
            df["raw_val"] = pd.to_numeric(df[val_col], errors="coerce")
            sort_cols = ["date", "raw_val"] if "date" in df.columns else ["raw_val"]
            df = df.dropna(subset=sort_cols)
            if "date" in df.columns:
                df = df.sort_values("date")
            df = df.reset_index(drop=True)

            if not df.empty:
                median_raw = float(df["raw_val"].median())
                scale_to_bps = val_col != "bps" and median_raw < 25.0
                bps_series = df["raw_val"] * 100.0 if scale_to_bps else df["raw_val"]

                latest_bps = _to_float(bps_series.iloc[-1])
                if len(bps_series) >= 2:
                    prior_bps = _to_float(bps_series.iloc[-2])
                if "date" in df.columns and pd.notna(df["date"].iloc[-1]):
                    as_of = pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d")

                widening_streak = _series_tail_streak(bps_series, positive=True)
                z_score_90d = _series_tail_zscore(bps_series, window=90, min_periods=10)

    if latest_bps is None:
        fallback_val = _to_float(
            _first_present_key(baa_payload, ("latest_bps", "latest_value"))
            or cp1_status_obj.get("value")
        )
        if fallback_val is not None:
            latest_bps = fallback_val * 100.0 if fallback_val < 25.0 else fallback_val

    delta_bps = (
        round(latest_bps - prior_bps, 2)
        if (latest_bps is not None and prior_bps is not None)
        else None
    )

    veto_reasons: list[str] = []
    if latest_bps is not None and latest_bps >= 600.0:
        veto_reasons.append(f"BAA-10Y at {latest_bps:.1f} bps (>= 600 bps threshold)")
    if widening_streak >= 3:
        veto_reasons.append(f"BAA-10Y widening {widening_streak} straight sessions")
    if z_score_90d is not None and z_score_90d > 2.0:
        veto_reasons.append(f"BAA-10Y 90d Z-score at {z_score_90d:+.2f}σ (> +2.0σ)")

    status_raw = str(_clean_str(cp1_status_obj.get("status")) or "").upper()
    if veto_reasons or status_raw in {"RED", "VETO", "BREACH", "FAIL"}:
        vetoed = True
        status = "RED"
        if not veto_reasons:
            veto_reasons.append(f"CP1 status flagged as {status_raw}")
    elif latest_bps is not None:
        vetoed = False
        status = "GREEN"
    else:
        vetoed = False
        status = status_raw if status_raw else "UNKNOWN"

    return {
        "checkpoint": "CP1",
        "name": "BAA-10Y Credit Spread",
        "status": status,
        "vetoed": vetoed,
        "as_of": as_of,
        "latest_bps": round(latest_bps, 2) if latest_bps is not None else None,
        "latest_pct": round(latest_bps / 100.0, 3) if latest_bps is not None else None,
        "prior_bps": round(prior_bps, 2) if prior_bps is not None else None,
        "delta_bps": delta_bps,
        "widening_streak_days": widening_streak,
        "z_score_90d": round(z_score_90d, 3) if z_score_90d is not None else None,
        "veto_reasons": veto_reasons,
    }


def _extract_cp2_jobless_claims(
    raw_data: dict[str, Any],
    indicator_statuses: dict[str, Any],
) -> dict[str, Any]:
    """Extract CP2 Initial Jobless Claims metrics and Gate 1 veto status."""
    claims_payload = (
        raw_data.get("jobless_claims")
        if isinstance(raw_data.get("jobless_claims"), dict)
        else (raw_data.get("empsit") if isinstance(raw_data.get("empsit"), dict) else {})
    )
    cp2_status_obj = (
        indicator_statuses.get("cp2") if isinstance(indicator_statuses.get("cp2"), dict) else {}
    )

    records = claims_payload.get("timeseries") or claims_payload.get("observations") or []
    latest_claims: float | None = None
    prior_claims: float | None = None
    as_of: str | None = _clean_str(claims_payload.get("as_of"))
    rising_streak = 0
    z_score_52w: float | None = None

    if isinstance(records, list) and records:
        df = pd.DataFrame(records)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        val_col = next((c for c in ("value", "claims", "close") if c in df.columns), None)
        if val_col is not None:
            df["claims"] = pd.to_numeric(df[val_col], errors="coerce")
            sort_cols = ["date", "claims"] if "date" in df.columns else ["claims"]
            df = df.dropna(subset=sort_cols)
            if "date" in df.columns:
                df = df.sort_values("date")
            df = df.reset_index(drop=True)

            if not df.empty:
                claims_series = df["claims"].copy()
                if float(claims_series.median()) < 2000.0:
                    claims_series = claims_series * 1000.0

                latest_claims = _to_float(claims_series.iloc[-1])
                if len(claims_series) >= 2:
                    prior_claims = _to_float(claims_series.iloc[-2])
                if "date" in df.columns and pd.notna(df["date"].iloc[-1]):
                    as_of = pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d")

                rising_streak = _series_tail_streak(claims_series, positive=True)
                z_score_52w = _series_tail_zscore(claims_series, window=52, min_periods=8)

    if latest_claims is None:
        snap = claims_payload.get("snapshot") if isinstance(claims_payload.get("snapshot"), dict) else {}
        claims_k = _to_float(snap.get("latest_claims_k"))
        fallback_val = _to_float(
            _first_present_key(snap, ("latest_claims",))
            or claims_payload.get("latest_claims")
            or (claims_k * 1000.0 if claims_k is not None else None)
            or cp2_status_obj.get("value")
        )
        if fallback_val is not None:
            latest_claims = fallback_val * 1000.0 if fallback_val < 2000.0 else fallback_val

    latest_k = round(latest_claims / 1000.0, 2) if latest_claims is not None else None
    prior_k = round(prior_claims / 1000.0, 2) if prior_claims is not None else None
    wow_k = (
        round((latest_claims - prior_claims) / 1000.0, 2)
        if (latest_claims is not None and prior_claims is not None)
        else None
    )

    veto_reasons: list[str] = []
    if rising_streak >= 3:
        veto_reasons.append(f"Initial claims rising {rising_streak} straight weeks")
    if z_score_52w is not None and z_score_52w > 2.0:
        veto_reasons.append(f"Initial claims 52w Z-score at {z_score_52w:+.2f}σ (> +2.0σ)")

    status_raw = str(_clean_str(cp2_status_obj.get("status")) or "").upper()
    if veto_reasons or status_raw in {"RED", "VETO", "BREACH", "FAIL"}:
        vetoed = True
        status = "RED"
        if not veto_reasons:
            veto_reasons.append(f"CP2 status flagged as {status_raw}")
    elif latest_k is not None:
        vetoed = False
        status = "GREEN"
    else:
        vetoed = False
        status = status_raw if status_raw else "UNKNOWN"

    return {
        "checkpoint": "CP2",
        "name": "Initial Jobless Claims",
        "status": status,
        "vetoed": vetoed,
        "as_of": as_of,
        "latest_claims": int(round(latest_claims)) if latest_claims is not None else None,
        "latest_claims_k": latest_k,
        "prior_claims_k": prior_k,
        "wow_change_k": wow_k,
        "rising_streak_weeks": rising_streak,
        "z_score_52w": round(z_score_52w, 3) if z_score_52w is not None else None,
        "veto_reasons": veto_reasons,
    }


def _extract_gate0_2_indicators(
    raw_data: dict[str, Any],
    indicator_statuses: dict[str, Any],
) -> dict[str, Any]:
    """Extract normalized Gate 0 and Gate 2 market/macro numeric readings."""
    indicators: dict[str, dict[str, Any]] = {}

    dxy_obj = raw_data.get("dxy_20dma")
    dxy_val: float | None = None
    dxy_sma20: float | None = None
    if isinstance(dxy_obj, dict):
        dxy_val = _to_float(_first_present_key(dxy_obj, ("latest_close", "close", "value")))
        dxy_sma20 = _to_float(_first_present_key(dxy_obj, ("sma_20", "latest_sma_20")))
    elif isinstance(dxy_obj, pd.DataFrame) and not dxy_obj.empty:
        if "close" in dxy_obj.columns and dxy_obj["close"].notna().any():
            dxy_val = _to_float(dxy_obj["close"].dropna().iloc[-1])
        if "sma_20" in dxy_obj.columns and dxy_obj["sma_20"].notna().any():
            dxy_sma20 = _to_float(dxy_obj["sma_20"].dropna().iloc[-1])
    indicators["dxy_20dma"] = {
        "value": round(dxy_val, 3) if dxy_val is not None else None,
        "sma_20": round(dxy_sma20, 3) if dxy_sma20 is not None else None,
        "above_sma_20": (
            (dxy_val > dxy_sma20) if (dxy_val is not None and dxy_sma20 is not None) else None
        ),
    }

    cg_obj = (
        raw_data.get("copper_gold_timeseries")
        if isinstance(raw_data.get("copper_gold_timeseries"), dict)
        else {}
    )
    cg_ts = cg_obj.get("timeseries") if isinstance(cg_obj.get("timeseries"), list) else []
    last_cg = cg_ts[-1] if cg_ts and isinstance(cg_ts[-1], dict) else {}
    cg_ratio = _to_float(_first_present_key(last_cg, ("ratio", "raw_ratio")))
    cg_sma20 = _to_float(last_cg.get("sma_20"))
    if cg_ratio is None:
        cg_ratio = _to_float(cg_obj.get("latest_ratio"))
    if cg_sma20 is None:
        cg_sma20 = _to_float(cg_obj.get("latest_sma_20"))
    indicators["copper_gold"] = {
        "ratio": round(cg_ratio, 4) if cg_ratio is not None else None,
        "sma_20": round(cg_sma20, 4) if cg_sma20 is not None else None,
        "above_sma_20": (
            (cg_ratio > cg_sma20) if (cg_ratio is not None and cg_sma20 is not None) else None
        ),
        "as_of": _clean_str(last_cg.get("date")) or _clean_str(cg_obj.get("as_of")),
    }

    yoy_obj = raw_data.get("sp500_yoy")
    spx_yoy: float | None = None
    spy_yoy: float | None = None
    yoy_as_of: str | None = None
    if isinstance(yoy_obj, dict):
        spx_yoy = _to_float(_first_present_key(yoy_obj, ("spx_yoy_price_return_pct", "spx_yoy_pct")))
        spy_yoy = _to_float(_first_present_key(yoy_obj, ("spy_yoy_total_return_pct", "spy_yoy_pct")))
        yoy_as_of = _clean_str(yoy_obj.get("as_of"))
    elif isinstance(yoy_obj, pd.DataFrame) and not yoy_obj.empty:
        if "spx_yoy_price_return" in yoy_obj.columns and yoy_obj["spx_yoy_price_return"].notna().any():
            s_clean = yoy_obj["spx_yoy_price_return"].dropna()
            spx_yoy = _to_float(s_clean.iloc[-1])
            yoy_as_of = pd.Timestamp(s_clean.index[-1]).strftime("%Y-%m-%d")
        if "spy_yoy_total_return" in yoy_obj.columns and yoy_obj["spy_yoy_total_return"].notna().any():
            spy_yoy = _to_float(yoy_obj["spy_yoy_total_return"].dropna().iloc[-1])
    indicators["sp500_yoy"] = {
        "spx_price_yoy_pct": round(spx_yoy, 2) if spx_yoy is not None else None,
        "spy_total_yoy_pct": round(spy_yoy, 2) if spy_yoy is not None else None,
        "positive": (spx_yoy >= 0.0) if spx_yoy is not None else None,
        "as_of": yoy_as_of,
    }

    vix_obj = raw_data.get("vix6m") if isinstance(raw_data.get("vix6m"), dict) else {}
    vix_summary = vix_obj.get("summary") if isinstance(vix_obj.get("summary"), dict) else {}
    vix_val = _to_float(_first_present_key(vix_summary, ("latest_close",)) or vix_obj.get("latest_close"))
    if vix_val is None and isinstance(vix_obj.get("observations"), list) and vix_obj["observations"]:
        last_v = vix_obj["observations"][-1]
        if isinstance(last_v, dict):
            vix_val = _to_float(_first_present_key(last_v, ("close", "value")))
    indicators["vix6m"] = {
        "value": round(vix_val, 2) if vix_val is not None else None,
    }

    lsta_obj = (
        raw_data.get("lsta_timeseries")
        if isinstance(raw_data.get("lsta_timeseries"), dict)
        else {}
    )
    lsta_val = _to_float(lsta_obj.get("latest_value"))
    if lsta_val is None and isinstance(lsta_obj.get("observations"), list) and lsta_obj["observations"]:
        last_l = lsta_obj["observations"][-1]
        if isinstance(last_l, dict):
            lsta_val = _to_float(_first_present_key(last_l, ("value", "close")))
    indicators["lsta"] = {
        "value": round(lsta_val, 3) if lsta_val is not None else None,
    }

    for raw_key, status_val in indicator_statuses.items():
        key_l = str(raw_key).strip().lower()
        if not key_l or key_l in {"cp1", "cp2"} or key_l in indicators:
            continue
        if isinstance(status_val, dict):
            num_val = _to_float(status_val.get("value"))
            indicators[key_l] = {
                "value": round(num_val, 4) if num_val is not None else status_val.get("value"),
                "status": status_val.get("status"),
            }

    return indicators


def _extract_profit_margins(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Extract quarterly S&P 500 profit margins, QoQ change, and trend direction."""
    margin_obj = (
        raw_data.get("sp500_margin")
        if isinstance(raw_data.get("sp500_margin"), dict)
        else (raw_data.get("margin") if isinstance(raw_data.get("margin"), dict) else {})
    )

    net_latest = _to_float(margin_obj.get("latest_net_margin_pct"))
    net_prior = _to_float(margin_obj.get("prior_net_margin_pct"))
    op_latest = _to_float(margin_obj.get("latest_operating_margin_pct"))
    op_prior = _to_float(margin_obj.get("prior_operating_margin_pct"))

    if net_latest is not None:
        metric_used = "net_margin_pct"
        latest_val = net_latest
        prior_val = net_prior
        qoq_delta = _to_float(margin_obj.get("net_margin_qoq_pp"))
    elif op_latest is not None:
        metric_used = "operating_margin_pct"
        latest_val = op_latest
        prior_val = op_prior
        qoq_delta = _to_float(margin_obj.get("operating_margin_qoq_pp"))
    else:
        metric_used = "value"
        latest_val = _to_float(margin_obj.get("latest_value"))
        prior_val = _to_float(margin_obj.get("prior_value"))
        qoq_delta = None

    ts = margin_obj.get("timeseries") if isinstance(margin_obj.get("timeseries"), list) else []
    valid_pts = [pt for pt in ts if isinstance(pt, dict)]
    if (latest_val is None or prior_val is None) and valid_pts:
        last_pt = valid_pts[-1]
        if latest_val is None:
            latest_val = _to_float(
                _first_present_key(last_pt, ("net_margin_pct", "operating_margin_pct", "value"))
            )
        if prior_val is None and len(valid_pts) >= 2:
            prev_pt = valid_pts[-2]
            prior_val = _to_float(
                _first_present_key(prev_pt, ("net_margin_pct", "operating_margin_pct", "value"))
            )

    if qoq_delta is None and latest_val is not None and prior_val is not None:
        qoq_delta = latest_val - prior_val

    if qoq_delta is None:
        direction = "unknown"
    elif qoq_delta > 0.05:
        direction = "expanding"
    elif qoq_delta < -0.05:
        direction = "compressing"
    else:
        direction = "flat"

    as_of = _clean_str(margin_obj.get("as_of"))
    if as_of is None and valid_pts:
        as_of = _clean_str(_first_present_key(valid_pts[-1], ("date", "quarter")))

    return {
        "metric": metric_used,
        "as_of": as_of,
        "latest_value": round(latest_val, 2) if latest_val is not None else None,
        "prior_value": round(prior_val, 2) if prior_val is not None else None,
        "qoq_delta": round(qoq_delta, 2) if qoq_delta is not None else None,
        "direction": direction,
        "operating_margin_latest_pct": round(op_latest, 2) if op_latest is not None else None,
        "net_margin_latest_pct": round(net_latest, 2) if net_latest is not None else None,
    }


def _extract_breadth_rsi(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Extract S&P 500 Breadth RSI across 14d, 20d, 50d, and 200d horizons."""
    per_horizon: dict[str, float | None] = {h: None for h in RSI_HORIZONS}
    signals_by_horizon: dict[str, str | None] = {h: None for h in RSI_HORIZONS}

    multi = (
        raw_data.get("breadth_rsi_multi")
        if isinstance(raw_data.get("breadth_rsi_multi"), dict)
        else {}
    )
    horizons_map = multi.get("horizons") if isinstance(multi.get("horizons"), dict) else {}
    as_of: str | None = _clean_str(multi.get("as_of"))

    single_key_map = {
        "14d": "breadth_rsi_14d",
        "20d": "breadth_rsi_20d",
        "50d": "breadth_rsi_50d",
        "200d": "breadth_rsi",
    }

    for horizon in RSI_HORIZONS:
        h_info = horizons_map.get(horizon) if isinstance(horizons_map.get(horizon), dict) else {}
        s_info = (
            raw_data.get(single_key_map[horizon])
            if isinstance(raw_data.get(single_key_map[horizon]), dict)
            else {}
        )

        val: float | None = None
        for source in (h_info, s_info):
            val = _to_float(_first_present_key(source, ("breadth_rsi", "rsi")))
            if val is not None:
                break
            hist = source.get("history")
            if isinstance(hist, list) and hist and isinstance(hist[-1], dict):
                val = _to_float(_first_present_key(hist[-1], ("rsi", "breadth_rsi")))
                if val is not None:
                    break

        per_horizon[horizon] = round(val, 2) if val is not None else None
        signals_by_horizon[horizon] = _clean_str(h_info.get("signal")) or _clean_str(
            s_info.get("signal")
        )
        if as_of is None:
            as_of = _clean_str(s_info.get("date")) or _clean_str(h_info.get("date"))

    numeric_vals = [v for v in per_horizon.values() if v is not None]
    avg_rsi = round(float(np.mean(numeric_vals)), 2) if numeric_vals else None

    if avg_rsi is None:
        posture = "unknown"
    elif avg_rsi >= 65.0:
        posture = "strong_bullish"
    elif avg_rsi >= 52.0:
        posture = "constructive"
    elif avg_rsi >= 42.0:
        posture = "mixed_neutral"
    elif avg_rsi >= 30.0:
        posture = "weak_defensive"
    else:
        posture = "oversold_stress"

    return {
        "as_of": as_of,
        "by_horizon": per_horizon,
        "signals_by_horizon": signals_by_horizon,
        "avg_rsi": avg_rsi,
        "breadth_posture": posture,
        "horizons_populated": len(numeric_vals),
    }


def _build_macro_summary_text(
    regime: str,
    cp1: dict[str, Any],
    cp2: dict[str, Any],
    margins: dict[str, Any],
    breadth: dict[str, Any],
    gate1_vetoed: bool,
) -> str:
    """Create a concise plain-English summary of current macro readings."""
    parts: list[str] = [f"Regime is {regime.replace('_', ' ')}"]

    if gate1_vetoed:
        reasons = "; ".join(cp1.get("veto_reasons", []) + cp2.get("veto_reasons", []))
        parts.append(f"with an active Gate 1 macro veto ({reasons or 'threshold breach'})")
    else:
        cp1_txt = (
            f"BAA-10Y spread at {cp1['latest_bps']:.1f} bps"
            if cp1.get("latest_bps") is not None
            else "BAA-10Y pending"
        )
        cp2_txt = (
            f"jobless claims at {cp2['latest_claims_k']:.1f}K"
            if cp2.get("latest_claims_k") is not None
            else "jobless claims pending"
        )
        parts.append(f"with Gate 1 clear ({cp1_txt}; {cp2_txt})")

    if margins.get("latest_value") is not None:
        qoq = margins.get("qoq_delta")
        qoq_str = f" ({qoq:+.2f} pp QoQ, {margins['direction']})" if qoq is not None else ""
        parts.append(f"S&P 500 profit margins are {margins['latest_value']:.2f}%{qoq_str}")

    if breadth.get("avg_rsi") is not None:
        parts.append(
            f"multi-horizon Breadth RSI averages {breadth['avg_rsi']:.1f} "
            f"({breadth['breadth_posture'].replace('_', ' ')})"
        )

    return ". ".join(parts) + "."


def build_macro_context(
    raw_data: dict[str, Any] | None = None,
    scores: dict[str, Any] | None = None,
    signals: dict[str, Any] | None = None,
    indicator_statuses: dict[str, Any] | None = None,
    regime_override: str | None = None,
) -> dict[str, Any]:
    """Build a normalized `macro_context` dictionary from live or partial inputs."""
    data_map = raw_data if isinstance(raw_data, dict) else {}
    scores_map = scores if isinstance(scores, dict) else {}
    signals_map = signals if isinstance(signals, dict) else {}
    statuses_map = indicator_statuses if isinstance(indicator_statuses, dict) else {}

    raw_regime = (
        regime_override
        or signals_map.get("regime")
        or scores_map.get("regime")
        or data_map.get("active_regime")
        or "cautious"
    )
    active_regime = _normalize_regime(raw_regime)

    cp1 = _extract_cp1_baa_spread(data_map, statuses_map)
    cp2 = _extract_cp2_jobless_claims(data_map, statuses_map)
    gate1_vetoed = bool(cp1.get("vetoed")) or bool(cp2.get("vetoed"))

    if gate1_vetoed and regime_override is None and signals_map.get("regime") is None:
        active_regime = "high_stress"

    gate0_2 = _extract_gate0_2_indicators(data_map, statuses_map)
    profit_margins = _extract_profit_margins(data_map)
    breadth_rsi = _extract_breadth_rsi(data_map)

    summary_text = _build_macro_summary_text(
        regime=active_regime,
        cp1=cp1,
        cp2=cp2,
        margins=profit_margins,
        breadth=breadth_rsi,
        gate1_vetoed=gate1_vetoed,
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "active_regime": active_regime,
        "gate1_veto": {
            "vetoed": gate1_vetoed,
            "cp1_baa_spread": cp1,
            "cp2_jobless_claims": cp2,
        },
        "gate0_2_indicators": gate0_2,
        "profit_margins": profit_margins,
        "breadth_rsi": breadth_rsi,
        "scores_summary": {
            "total_score": _to_float(scores_map.get("total_score")),
            "macro_score": _to_float(scores_map.get("macro_score")),
            "technical_score": _to_float(scores_map.get("technical_score")),
        },
        "interpretation": summary_text,
    }


def _interpret_holding_against_macro(
    ticker: str,
    macro_context: dict[str, Any],
    row_meta: dict[str, Any] | None = None,
    etf_stock_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate plain-English guidance and numeric macro snapshot for one stock."""
    meta = row_meta if isinstance(row_meta, dict) else {}
    stock_info = etf_stock_meta if isinstance(etf_stock_meta, dict) else {}

    company = _clean_str(meta.get("company")) or _clean_str(stock_info.get("company"))
    sector = _clean_str(meta.get("sector")) or _clean_str(stock_info.get("sector"))
    industry = _clean_str(meta.get("industry")) or _clean_str(stock_info.get("industry"))
    etfs = stock_info.get("etfs") if isinstance(stock_info.get("etfs"), list) else []
    max_weight_pct = _to_float(stock_info.get("max_weight_pct"))
    market_cap = _to_float(meta.get("market_cap")) or _to_float(stock_info.get("market_cap"))

    regime = str(macro_context.get("active_regime") or "cautious")
    veto_obj = (
        macro_context.get("gate1_veto")
        if isinstance(macro_context.get("gate1_veto"), dict)
        else {}
    )
    vetoed = bool(veto_obj.get("vetoed"))

    margins = (
        macro_context.get("profit_margins")
        if isinstance(macro_context.get("profit_margins"), dict)
        else {}
    )
    breadth = (
        macro_context.get("breadth_rsi")
        if isinstance(macro_context.get("breadth_rsi"), dict)
        else {}
    )
    g02 = (
        macro_context.get("gate0_2_indicators")
        if isinstance(macro_context.get("gate0_2_indicators"), dict)
        else {}
    )

    m_val = _to_float(margins.get("latest_value"))
    m_qoq = _to_float(margins.get("qoq_delta"))
    m_dir = str(margins.get("direction") or "unknown")

    avg_rsi = _to_float(breadth.get("avg_rsi"))
    posture = str(breadth.get("breadth_posture") or "unknown")

    cp1_bps = _to_float((veto_obj.get("cp1_baa_spread") or {}).get("latest_bps"))
    cp2_k = _to_float((veto_obj.get("cp2_jobless_claims") or {}).get("latest_claims_k"))
    spx_yoy = _to_float((g02.get("sp500_yoy") or {}).get("spx_price_yoy_pct"))

    ticker_rsi_14 = _to_float(_first_present_key(meta, ("RSI 14d", "rsi_14d", "rsi")))

    label = f"{ticker} ({company})" if company and company.upper() != ticker else ticker
    context_bits: list[str] = []
    if sector:
        context_bits.append(f"{sector} / {industry}" if industry and industry.upper() != "N/A" else sector)
    if etfs:
        etf_preview = ", ".join(etfs[:4]) + ("..." if len(etfs) > 4 else "")
        w_str = f", peak top-10 weight {max_weight_pct:.2f}%" if max_weight_pct is not None else ""
        context_bits.append(f"top-10 in {etf_preview}{w_str}")
    context_prefix = f" [{' | '.join(context_bits)}]" if context_bits else ""

    sentences: list[str] = []

    if vetoed:
        sentences.append(
            f"{label}{context_prefix}: Gate 1 veto is active ({regime.replace('_', ' ')}), "
            "so favor capital preservation and strict risk limits on new adds."
        )
    elif regime == "risk_on":
        sentences.append(
            f"{label}{context_prefix}: Operating in a risk-on regime with Gate 1 clear, "
            "supporting constructive trend exposure."
        )
    elif regime == "cautious":
        sentences.append(
            f"{label}{context_prefix}: Operating in a cautious regime with Gate 1 clear; "
            "size positions selectively and watch confirmation."
        )
    else:
        sentences.append(
            f"{label}{context_prefix}: Operating in an {regime.replace('_', ' ')} backdrop; "
            "keep position sizing disciplined."
        )

    if m_val is not None:
        qoq_clause = f" ({m_qoq:+.2f} pp QoQ)" if m_qoq is not None else ""
        if m_dir == "expanding":
            sentences.append(
                f"Index profit margins are expanding at {m_val:.2f}%{qoq_clause}, "
                "aiding earnings durability."
            )
        elif m_dir == "compressing":
            sentences.append(
                f"Index profit margins are compressing at {m_val:.2f}%{qoq_clause}, "
                "raising margin pressure."
            )
        else:
            sentences.append(f"Index profit margins are steady at {m_val:.2f}%{qoq_clause}.")

    if avg_rsi is not None:
        if avg_rsi >= 65.0:
            sentences.append(
                f"Breadth RSI averages {avg_rsi:.1f} ({posture}), showing broad upside momentum."
            )
        elif avg_rsi <= 35.0:
            sentences.append(
                f"Breadth RSI averages {avg_rsi:.1f} ({posture}), reflecting stretched downside breadth."
            )
        else:
            sentences.append(f"Breadth RSI averages {avg_rsi:.1f} ({posture}).")

    if ticker_rsi_14 is not None:
        if ticker_rsi_14 >= 70.0:
            sentences.append(f"Single-name 14d RSI is overbought at {ticker_rsi_14:.1f}.")
        elif ticker_rsi_14 <= 30.0:
            sentences.append(f"Single-name 14d RSI is oversold at {ticker_rsi_14:.1f}.")

    by_horizon = breadth.get("by_horizon") if isinstance(breadth.get("by_horizon"), dict) else {}

    return {
        "ticker": ticker,
        "company": company,
        "sector": sector,
        "industry": industry,
        "etfs": etfs,
        "max_weight_pct": max_weight_pct,
        "market_cap": market_cap,
        "numeric_readings": {
            "active_regime": regime,
            "gate1_vetoed": vetoed,
            "cp1_baa_spread_bps": cp1_bps,
            "cp2_jobless_claims_k": cp2_k,
            "sp500_margin_pct": m_val,
            "sp500_margin_qoq_pp": m_qoq,
            "breadth_rsi_avg": avg_rsi,
            "breadth_rsi_14d": _to_float(by_horizon.get("14d")),
            "breadth_rsi_20d": _to_float(by_horizon.get("20d")),
            "breadth_rsi_50d": _to_float(by_horizon.get("50d")),
            "breadth_rsi_200d": _to_float(by_horizon.get("200d")),
            "spx_yoy_price_pct": spx_yoy,
            "ticker_rsi_14d": ticker_rsi_14,
            "etf_top10_count": len(etfs),
            "max_weight_pct": max_weight_pct,
            "market_cap": market_cap,
        },
        "interpretation": " ".join(sentences),
    }


def _collect_candidate_rows_and_tickers(
    candidates: Any,
    raw_data: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize candidate rows and ordered unique tickers from list, DataFrame, or raw_data."""
    rows: list[dict[str, Any]] = []
    ordered_tickers: list[str] = []

    def _register(sym: str) -> None:
        if sym and sym not in ordered_tickers:
            ordered_tickers.append(sym)

    if isinstance(candidates, pd.DataFrame):
        if not candidates.empty:
            sym_col = next(
                (c for c in ("Ticker", "ticker", "Symbol", "symbol") if c in candidates.columns),
                None,
            )
            for _, rec in candidates.iterrows():
                row_dict = {str(k): (None if _is_missing(v) else v) for k, v in rec.items()}
                sym = _clean_ticker(row_dict.get(sym_col) if sym_col else None)
                if sym:
                    row_dict["Ticker"] = sym
                    rows.append(row_dict)
                    _register(sym)
    elif isinstance(candidates, (list, tuple, set)):
        for item in candidates:
            if isinstance(item, dict):
                sym = _clean_ticker(_first_present_key(item, ("Ticker", "ticker", "Symbol", "symbol")))
                if sym:
                    copied = dict(item)
                    copied["Ticker"] = sym
                    rows.append(copied)
                    _register(sym)
            else:
                sym = _clean_ticker(item)
                if sym:
                    rows.append({"Ticker": sym})
                    _register(sym)
    elif isinstance(candidates, str):
        sym = _clean_ticker(candidates)
        if sym:
            rows.append({"Ticker": sym})
            _register(sym)

    if not rows and isinstance(raw_data, dict):
        multi = raw_data.get("sp500_rsi_multi")
        if (
            isinstance(multi, dict)
            and isinstance(multi.get("df"), pd.DataFrame)
            and not multi["df"].empty
        ):
            sub_rows, sub_tkrs = _collect_candidate_rows_and_tickers(multi["df"], raw_data=None)
            rows.extend(sub_rows)
            for sym in sub_tkrs:
                _register(sym)
        elif (
            isinstance(raw_data.get("constituents_df"), pd.DataFrame)
            and not raw_data["constituents_df"].empty
        ):
            sub_rows, sub_tkrs = _collect_candidate_rows_and_tickers(
                raw_data["constituents_df"], raw_data=None
            )
            rows.extend(sub_rows)
            for sym in sub_tkrs:
                _register(sym)

    return rows, ordered_tickers


def filter_and_interpret_etf_top10(
    macro_context: dict[str, Any],
    etf_top10: Any = None,
    candidates: Any = None,
    raw_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Scope candidate rows and unique stock tickers strictly to the `etf_top10`
    universe (from `etf_top10.json`), attach numeric macro context fields and
    ETF constituent metadata, and generate plain-English interpretations.
    """
    ctx = (
        macro_context
        if isinstance(macro_context, dict)
        else build_macro_context(raw_data=raw_data)
    )
    payload = load_etf_top10_payload(etf_top10)
    top10_tickers = _extract_top10_tickers(payload)
    top10_set = set(top10_tickers)
    stock_meta_map = _build_etf_stock_metadata(payload)

    candidate_rows, candidate_tickers = _collect_candidate_rows_and_tickers(
        candidates=candidates, raw_data=raw_data
    )
    candidate_set = set(candidate_tickers)

    vetoed = bool((ctx.get("gate1_veto") or {}).get("vetoed"))
    margin_latest = (ctx.get("profit_margins") or {}).get("latest_value")
    breadth_avg = (ctx.get("breadth_rsi") or {}).get("avg_rsi")
    active_regime = ctx.get("active_regime")

    cand_by_ticker: dict[str, dict[str, Any]] = {}
    for row in candidate_rows:
        sym = _clean_ticker(_first_present_key(row, ("Ticker", "ticker", "Symbol", "symbol")))
        if sym and sym not in cand_by_ticker:
            cand_by_ticker[sym] = row

    filtered_rows: list[dict[str, Any]] = []
    meta_by_ticker: dict[str, dict[str, Any]] = {}

    # Emit a row for EVERY ticker in etf_top10.json (200+), not just matched candidates
    for sym in top10_tickers:
        base_row = dict(cand_by_ticker.get(sym, {}))
        s_info = stock_meta_map.get(sym, {})

        base_row["Ticker"] = sym
        base_row["company"] = _clean_str(base_row.get("company")) or s_info.get("company")
        base_row["sector"] = _clean_str(base_row.get("sector")) or s_info.get("sector")
        base_row["industry"] = _clean_str(base_row.get("industry")) or s_info.get("industry")
        base_row["etf_top10_etfs"] = s_info.get("etfs", [])
        base_row["etf_top10_max_weight_pct"] = s_info.get("max_weight_pct")
        base_row["macro_regime"] = active_regime
        base_row["gate1_vetoed"] = vetoed
        base_row["sp500_margin_pct"] = margin_latest
        base_row["breadth_rsi_avg"] = breadth_avg

        filtered_rows.append(base_row)
        meta_by_ticker[sym] = base_row

    matched_tickers = [t for t in top10_tickers if t in candidate_set]
    filtered_unique_tickers = list(top10_tickers)

    holdings_interpretations = [
        _interpret_holding_against_macro(
            ticker=t,
            macro_context=ctx,
            row_meta=meta_by_ticker.get(t),
            etf_stock_meta=stock_meta_map.get(t),
        )
        for t in filtered_unique_tickers
    ]

    return {
        "etf_top10_as_of": _clean_str(payload.get("as_of")),
        "etf_top10": top10_tickers,
        "stock_metadata": stock_meta_map,
        "unique_tickers": filtered_unique_tickers,
        "matched_candidate_tickers": matched_tickers,
        "filtered_rows": filtered_rows,
        "holdings": holdings_interpretations,
        "macro_summary": ctx.get("interpretation", ""),
    }


def build_phase2_artifact(
    raw_data: dict[str, Any] | None = None,
    etf_top10: Any = None,
    candidates: Any = None,
    scores: dict[str, Any] | None = None,
    signals: dict[str, Any] | None = None,
    indicator_statuses: dict[str, Any] | None = None,
    regime_override: str | None = None,
) -> dict[str, Any]:
    """Build both `macro_context` and `top10_filtered` in one call."""
    ctx = build_macro_context(
        raw_data=raw_data,
        scores=scores,
        signals=signals,
        indicator_statuses=indicator_statuses,
        regime_override=regime_override,
    )
    top10_view = filter_and_interpret_etf_top10(
        macro_context=ctx,
        etf_top10=etf_top10,
        candidates=candidates,
        raw_data=raw_data,
    )
    return {
        "macro_context": ctx,
        "top10_filtered": top10_view,
    }


__all__ = [
    "VALID_REGIMES",
    "RSI_HORIZONS",
    "load_etf_top10_payload",
    "build_macro_context",
    "filter_and_interpret_etf_top10",
    "build_phase2_artifact",
]