#!/usr/bin/env python3
"""
logic/signals.py — Pure signal functions for the Visser Decision Tree.
No Streamlit. No network. No file I/O. Safe to unit-test.
"""

from __future__ import annotations

import pandas as pd

from config import (
    BREADTH_RSI_BUY,
    BREADTH_RSI_HOLD,
    BREADTH_RSI_REDUCE,
    BREADTH_RSI_SCALE,
    BREADTH_RSI_TRIM,
    CONFLUENCE_BONUS,
    ENTRY_TOLERANCE_PCT,
    MOMENTUM_RSI_EXTREME,
    VIX_HIGH,
    compute_size,
)


# ═══════════════════════════════════════════════════════════════
# PER-TICKER SIGNALS
# ═══════════════════════════════════════════════════════════════

def get_dynamic_signal(row: dict) -> str:
    """Generate a per-ticker signal string from its technical data.

    Args:
        row: dict with keys like "RSI 14d", "vs 200d %", "RSI Wk", "RSI Mo",
             "20>50", "200d dir"

    Returns:
        "Oversold (RSI<25) · At 200d MA (entry zone)" or "—"
    """
    reasons: list[str] = []

    rsi = _safe(row.get("RSI 14d"))
    if rsi is not None:
        if rsi < 25:
            reasons.append("Oversold (RSI<25)")
        elif rsi > 75:
            reasons.append("Overbought (RSI>75)")

    vs_200d = _safe(row.get("vs 200d %"))
    if vs_200d is not None:
        if -ENTRY_TOLERANCE_PCT <= vs_200d <= ENTRY_TOLERANCE_PCT:
            reasons.append("At 200d MA (entry zone)")
        elif vs_200d < -ENTRY_TOLERANCE_PCT:
            reasons.append("Below 200d MA (wait)")
        elif vs_200d > 10:
            reasons.append("Extended above MA")

    rsi_w = _safe(row.get("RSI Wk"))
    rsi_m = _safe(row.get("RSI Mo"))
    if rsi_w is not None and rsi_m is not None:
        if rsi_w > MOMENTUM_RSI_EXTREME and rsi_m > MOMENTUM_RSI_EXTREME:
            reasons.append("Momentum stretched (CP10)")

    if row.get("20>50") == "❌" and row.get("200d dir") == "↓":
        reasons.append("⚠️ MECHANICAL STOP")

    return " · ".join(reasons) if reasons else "—"


def relative_signal(stock_rsi: float | None, spy_rsi: float | None) -> str:
    """Compare a stock's RSI to SPY's RSI.

    Returns:
        "+15 (Outperforming)" / "+8 (Above)" / "+2 (In line)" /
        "-7 (Below)" / "-18 (Oversold rel.)" / "—"
    """
    s_val = _safe(stock_rsi)
    b_val = _safe(spy_rsi)
    if s_val is None or b_val is None:
        return "—"

    delta = s_val - b_val
    if delta > 15:
        return f"{delta:+.0f} (Outperforming)"
    if delta > 5:
        return f"{delta:+.0f} (Above)"
    if delta >= -5:
        return f"{delta:+.0f} (In line)"
    if delta >= -15:
        return f"{delta:+.0f} (Below)"
    return f"{delta:+.0f} (Oversold rel.)"


def check_mechanical_stop(row: dict) -> bool:
    """True if 20d < 50d AND 200d turning down."""
    return row.get("20>50") == "❌" and row.get("200d dir") == "↓"


def check_partial_stop(row: dict) -> bool:
    """True if 20d < 50d but 200d still up."""
    return row.get("20>50") == "❌" and row.get("200d dir") != "↓"


def check_momentum_extreme(row: dict) -> bool:
    """True if weekly AND monthly RSI both > threshold."""
    rsi_w = _safe(row.get("RSI Wk"))
    rsi_m = _safe(row.get("RSI Mo"))
    if rsi_w is None or rsi_m is None:
        return False
    return rsi_w > MOMENTUM_RSI_EXTREME and rsi_m > MOMENTUM_RSI_EXTREME


def check_oversold(row: dict) -> bool:
    """True if RSI 14d < 25."""
    rsi = _safe(row.get("RSI 14d"))
    return rsi is not None and rsi < 25


def check_overbought(row: dict) -> bool:
    """True if RSI 14d > 75."""
    rsi = _safe(row.get("RSI 14d"))
    return rsi is not None and rsi > 75


def get_entry_zone(row: dict) -> str:
    """Classify distance from 200d MA.

    Returns: "entry" / "extended" / "below" / "unknown"
    """
    vs_200d = _safe(row.get("vs 200d %"))
    if vs_200d is None:
        return "unknown"
    if -ENTRY_TOLERANCE_PCT <= vs_200d <= ENTRY_TOLERANCE_PCT:
        return "entry"
    if vs_200d > 10:
        return "extended"
    if vs_200d < -ENTRY_TOLERANCE_PCT:
        return "below"
    return "unknown"


# ═══════════════════════════════════════════════════════════════
# MACRO SIGNALS
# ═══════════════════════════════════════════════════════════════

def get_breadth_signal(rsi_value: float | None) -> str:
    """Map breadth RSI to action.

    Returns: "STRONG BUY" / "BUY" / "HOLD" / "HOLD (don't add)" /
             "REDUCE" / "SELL/EXIT" / "—"
    """
    val = _safe(rsi_value)
    if val is None:
        return "—"
    if val < BREADTH_RSI_BUY:
        return "STRONG BUY"
    if val < BREADTH_RSI_SCALE:
        return "BUY"
    if val <= BREADTH_RSI_HOLD:
        return "HOLD"
    if val <= BREADTH_RSI_TRIM:
        return "HOLD (don't add)"
    if val <= BREADTH_RSI_REDUCE:
        return "REDUCE"
    return "SELL/EXIT"


def get_breadth_emoji(rsi_value: float | None) -> str:
    """Emoji for breadth RSI level."""
    val = _safe(rsi_value)
    if val is None:
        return "⚪"
    if val < BREADTH_RSI_SCALE:
        return "🟢"
    if val <= BREADTH_RSI_TRIM:
        return "🟡"
    if val <= BREADTH_RSI_REDUCE:
        return "🟠"
    return "🔴"


def get_vix6m_signal(level: float | None) -> str:
    """Map VIX6M level to regime description."""
    val = _safe(level)
    if val is None:
        return "—"
    if val < 15:
        return "Low expected volatility — complacent"
    if val < 20:
        return "Normal/neutral volatility regime"
    if val < 30:
        return "Elevated volatility — uncertainty priced in"
    return "High expected volatility — stress"


def get_vix_signal(level: float | None) -> str:
    """Map spot VIX to status."""
    val = _safe(level)
    if val is None:
        return "—"
    if val > VIX_HIGH:
        return "Elevated"
    if val > 20:
        return "Moderate"
    return "Low"


def get_baa_signal(bps: float | None, red_threshold: float = 600) -> str:
    """Map BAA spread to status."""
    val = _safe(bps)
    if val is None:
        return "—"
    if val > red_threshold:
        return "RED — credit stress"
    if val > red_threshold - 50:
        return "WATCH — approaching threshold"
    return "GREEN — credit comfortable"


def get_lsta_signal(trend: str | None) -> str:
    """Map LSTA trend to status."""
    if trend is None:
        return "—"
    if trend == "rising":
        return "GREEN — credit markets comfortable"
    if trend == "falling":
        return "RED — credit stress building"
    return "FLAT — no clear signal"


def get_qmj_signal(signal: str | None) -> str:
    """Map QMJ signal to status."""
    if signal is None:
        return "—"
    if signal == "inverted":
        return "RED — quality underperforming junk"
    return "GREEN — quality leading or flat"


def get_factor_v_signal(trend: str | None) -> str:
    """Map Factor V trend to status."""
    if trend is None:
        return "—"
    if trend == "falling_from_highs":
        return "GREEN — growth/momentum leading (risk-on)"
    if trend == "rising_from_lows":
        return "RED — value/momentum recovering (risk-off)"
    return "FLAT — no clear rotation"


def status_to_score_state(status: str | None) -> str:
    """Convert lowercase status ('red'/'green'/'yellow') to score_cp state."""
    norm = str(status or "yellow").strip().lower()
    if norm == "red":
        return "Red"
    if norm == "green":
        return "Green"
    return "Yellow"


# ═══════════════════════════════════════════════════════════════
# GATE-LEVEL AGGREGATION
# ═══════════════════════════════════════════════════════════════

def gate1_status(checks: dict) -> dict:
    """Evaluate Gate 1 (veto) from indicator values.

    Args:
        checks: {"baas": float, "claims": str, "sp_yoy": str, "margins": str}

    Returns:
        {"passed": bool, "reds": [...], "details": {...}}
    """
    reds: list[str] = []
    details: dict[str, str] = {}

    baas = _safe(checks.get("baas"))
    if baas is not None and baas > 600:
        reds.append("baas")
    details["baas"] = "🔴" if (baas or 0) > 600 else "🟢"

    claims = checks.get("claims", "")
    if "Rising" in str(claims):
        reds.append("claims")
    details["claims"] = "🔴" if "Rising" in str(claims) else "🟢"

    sp_yoy = checks.get("sp_yoy", "")
    if str(sp_yoy) == "Negative":
        reds.append("sp_yoy")
    details["sp_yoy"] = "🔴" if str(sp_yoy) == "Negative" else "🟢"

    margins = checks.get("margins", "")
    if "Declining" in str(margins):
        reds.append("margins")
    details["margins"] = "🔴" if "Declining" in str(margins) else "🟢"

    return {
        "passed": len(reds) == 0,
        "reds": reds,
        "details": details,
    }


def gate2_score(scores: dict) -> dict:
    """Aggregate Gate 2 checkpoint scores.

    Args:
        scores: {"cp5": float, "cp6": float, ..., "cp10": float,
                 "confluence_bull": bool, "confluence_bear": bool}

    Returns:
        {"raw_score": float, "size": int, "size_pct": int, "confluence_bear": bool}
    """
    confluence_bear = bool(scores.get("confluence_bear", False))
    confluence_bull = bool(scores.get("confluence_bull", False))

    cp_scores = [_safe(scores.get(f"cp{i}")) or 0.0 for i in range(5, 11)]
    raw = sum(cp_scores)
    if confluence_bull:
        raw += CONFLUENCE_BONUS

    size = compute_size(raw)

    return {
        "raw_score": raw,
        "size": size,
        "size_pct": size,
        "confluence_bear": confluence_bear,
    }


def ticker_alerts(df: pd.DataFrame, buy_list: list) -> list[dict]:
    """Generate a list of alerts from the ticker DataFrame.

    Returns:
        [{"type": "mechanical_stop", "tickers": [...], "severity": "warning"}, ...]
    """
    alerts: list[dict] = []
    if df is None or df.empty:
        return alerts

    buy_df = df[df["Ticker"].isin(buy_list)] if "Ticker" in df.columns else df
    if buy_df.empty:
        return alerts

    if "20>50" in buy_df.columns and "200d dir" in buy_df.columns:
        stopped = buy_df[(buy_df["20>50"] == "❌") & (buy_df["200d dir"] == "↓")]
        if not stopped.empty:
            alerts.append({
                "type": "mechanical_stop",
                "tickers": stopped["Ticker"].tolist(),
                "severity": "error",
                "message": "20<50 & 200d↓ — EXIT 100%",
            })

        partial = buy_df[(buy_df["20>50"] == "❌") & (buy_df["200d dir"] != "↓")]
        if not partial.empty:
            alerts.append({
                "type": "partial_stop",
                "tickers": partial["Ticker"].tolist(),
                "severity": "warning",
                "message": "20<50 (200d up) — REDUCE 50%",
            })

    if "RSI Wk" in buy_df.columns and "RSI Mo" in buy_df.columns:
        extreme = buy_df[
            buy_df["RSI Wk"].notna()
            & buy_df["RSI Mo"].notna()
            & (buy_df["RSI Wk"] > MOMENTUM_RSI_EXTREME)
            & (buy_df["RSI Mo"] > MOMENTUM_RSI_EXTREME)
        ]
        if not extreme.empty:
            alerts.append({
                "type": "momentum_extreme",
                "tickers": extreme["Ticker"].tolist(),
                "severity": "error",
                "message": "CP10: W+M RSI > 70 — 12-mo underperformance risk",
            })

    if "RSI 14d" in buy_df.columns:
        oversold = buy_df[buy_df["RSI 14d"].notna() & (buy_df["RSI 14d"] < 25)]
        if not oversold.empty:
            alerts.append({
                "type": "oversold",
                "tickers": oversold["Ticker"].tolist(),
                "severity": "success",
                "message": "RSI < 25 — potential buy signal",
            })

    if "vs S&P RSI" in buy_df.columns:
        rel_oversold = buy_df[
            buy_df["vs S&P RSI"].astype(str).str.contains("Oversold rel", na=False)
        ]
        if len(rel_oversold) >= 3:
            alerts.append({
                "type": "relative_oversold",
                "tickers": rel_oversold["Ticker"].tolist(),
                "severity": "success",
                "message": f"{len(rel_oversold)} names oversold vs S&P — Visser capitulation setup",
            })

    return alerts


# ═══════════════════════════════════════════════════════════════
# UTILITY & PIPELINE WRAPPER
# ═══════════════════════════════════════════════════════════════

def _safe(val) -> float | None:
    """Return float(val) or None if NaN/None/non-numeric."""
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def generate_trade_signals(
    df: pd.DataFrame | None = None,
    buy_list: list | None = None,
    scores: dict | None = None,
    signals: dict | None = None,
    override: str | None = None,
    **kwargs,
) -> dict:
    """Wrapper to return macro/trade signals dict for the app workflow."""
    if df is None or df.empty:
        alerts = []
    else:
        resolved_buy = (
            buy_list
            if buy_list is not None
            else (df["Ticker"].tolist() if "Ticker" in df.columns else [])
        )
        alerts = ticker_alerts(df, resolved_buy)

    return {
        "regime": override or "risk_on",
        "alerts": alerts,
    }