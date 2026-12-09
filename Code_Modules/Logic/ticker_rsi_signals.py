#!/usr/bin/env python3

# Looks at the individual tickers RSI


"""
Code_Modules/Logic/ticker_rsi_signals.py

Multi-timeframe S&P 500 ticker RSI classifier, crossover ("intercept") engine,
velocity/spread momentum calculator, breadth alignment tagger, divergence
detector, and noise/quality filter.

Consumes:
  - Code_Modules/Logic/rsi_signal_definitions.py
"""

from __future__ import annotations

import math
from typing import Any

from Code_Modules.Logic.rsi_signal_definitions import (
    INTERCEPT_DEFINITIONS,
    SIGNAL_DEFINITIONS,
    get_intercept_definition,
    get_signal_definition,
)

CHOP_MIN = 47.5
CHOP_MAX = 52.5
CHOP_SPREAD_MAX = 2.5
HIGH_CONVICTION_SPREAD = 3.5
EARLY_WATCH_SPREAD = 2.0
COIL_MAX_SPREAD = 4.0
MIN_HISTORY_BARS = 250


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


def classify_signal_tag(
    rsi_14d: float | None,
    rsi_20d: float | None,
    rsi_50d: float | None,
    rsi_200d: float | None,
) -> str:
    """Classify composite multi-timeframe RSI state (Signal_Tag)."""
    vals = [v for v in (rsi_14d, rsi_20d, rsi_50d, rsi_200d) if v is not None]
    if len(vals) == 4 and (max(vals) - min(vals)) <= COIL_MAX_SPREAD:
        return "Compression / Coil"

    if None not in (rsi_14d, rsi_20d, rsi_50d, rsi_200d):
        if (
            rsi_14d > rsi_20d > rsi_50d > rsi_200d
            and rsi_50d > 50.0
            and rsi_200d > 50.0
        ):
            return "Full Bullish Stack"

        if (
            rsi_14d < rsi_20d < rsi_50d < rsi_200d
            and rsi_50d < 50.0
            and rsi_200d < 50.0
        ):
            return "Full Bearish Stack"

    if rsi_14d is not None and rsi_50d is not None and rsi_200d is not None:
        if rsi_14d < 35.0 and rsi_50d > 50.0 and rsi_200d > 50.0:
            return "Pullback in Uptrend"
        if rsi_14d > 65.0 and rsi_50d < 48.0 and rsi_200d < 48.0:
            return "Counter-Trend Bounce"

    return "Mixed / Transitional"


def detect_intercept(
    rsi_50d: float | None,
    rsi_50d_prev: float | None,
    rsi_200d: float | None,
    rsi_200d_prev: float | None,
    rsi_14d: float | None = None,
    rsi_14d_prev: float | None = None,
    rsi_20d: float | None = None,
    rsi_20d_prev: float | None = None,
    slope_50d_5d: float | None = None,
    slope_200d_10d: float | None = None,
) -> tuple[str, float | None, str]:
    """Detect primary RSI crossover ('intercept'), approximate level, and why.

    Returns:
        (intercept_event, intercept_level, intercept_why)
    """
    # 1. Primary structural intercept: 50d vs 200d RSI
    if None not in (rsi_50d, rsi_50d_prev, rsi_200d, rsi_200d_prev):
        prev_diff = rsi_50d_prev - rsi_200d_prev
        curr_diff = rsi_50d - rsi_200d
        level = _round_opt((rsi_50d + rsi_200d) / 2.0, 1)

        if prev_diff <= 0.0 and curr_diff > 0.0:
            why_parts = [
                f"50d RSI ({rsi_50d:.1f}) crossed above 200d RSI ({rsi_200d:.1f})"
            ]
            if slope_50d_5d is not None:
                why_parts.append(f"50d 5d slope {slope_50d_5d:+.1f}")
            if slope_200d_10d is not None:
                why_parts.append(f"200d 10d slope {slope_200d_10d:+.1f}")
            return "50d_cross_above_200d", level, "; ".join(why_parts)

        if prev_diff >= 0.0 and curr_diff < 0.0:
            why_parts = [
                f"50d RSI ({rsi_50d:.1f}) crossed below 200d RSI ({rsi_200d:.1f})"
            ]
            if slope_50d_5d is not None:
                why_parts.append(f"50d 5d slope {slope_50d_5d:+.1f}")
            if slope_200d_10d is not None:
                why_parts.append(f"200d 10d slope {slope_200d_10d:+.1f}")
            return "50d_cross_below_200d", level, "; ".join(why_parts)

    # 2. Secondary swing-to-trend cross: 20d vs 50d RSI
    if None not in (rsi_20d, rsi_20d_prev, rsi_50d, rsi_50d_prev):
        prev_20_50 = rsi_20d_prev - rsi_50d_prev
        curr_20_50 = rsi_20d - rsi_50d
        if (prev_20_50 <= 0.0 < curr_20_50) or (prev_20_50 >= 0.0 > curr_20_50):
            level = _round_opt((rsi_20d + rsi_50d) / 2.0, 1)
            direction = "above" if curr_20_50 > 0.0 else "below"
            return (
                "20d_cross_50d",
                level,
                f"20d RSI ({rsi_20d:.1f}) crossed {direction} 50d RSI ({rsi_50d:.1f})",
            )

    # 3. Tactical cross: 14d vs 20d RSI
    if None not in (rsi_14d, rsi_14d_prev, rsi_20d, rsi_20d_prev):
        prev_14_20 = rsi_14d_prev - rsi_20d_prev
        curr_14_20 = rsi_14d - rsi_20d
        if (prev_14_20 <= 0.0 < curr_14_20) or (prev_14_20 >= 0.0 > curr_14_20):
            level = _round_opt((rsi_14d + rsi_20d) / 2.0, 1)
            direction = "above" if curr_14_20 > 0.0 else "below"
            return (
                "14d_cross_20d",
                level,
                f"14d RSI ({rsi_14d:.1f}) crossed {direction} 20d RSI ({rsi_20d:.1f})",
            )

    if rsi_50d is not None and rsi_200d is not None:
        pos = "above" if rsi_50d >= rsi_200d else "below"
        return "None", None, f"50d RSI remains {pos} 200d RSI; no fresh crossover"

    return "None", None, INTERCEPT_DEFINITIONS["None"]["why_it_happens"]


def classify_breadth_alignment(
    rsi_50d: float | None,
    rsi_200d: float | None,
    vs_spy_14d: float | None,
    breadth_rsi_50d: float | None = None,
    breadth_rsi_200d: float | None = None,
    sector_median_rsi_50d: float | None = None,
) -> str:
    """Compare stock RSI posture against macro breadth, sector, and SPY spread."""
    if vs_spy_14d is not None and vs_spy_14d <= -25.0 and (rsi_200d or 0.0) >= 48.0:
        return "Idiosyncratic Washout"

    stock_bullish = (
        rsi_50d is not None
        and rsi_200d is not None
        and rsi_50d >= 50.0
        and rsi_200d >= 48.0
    )
    breadth_bullish = (
        (breadth_rsi_50d is None or breadth_rsi_50d >= 50.0)
        and (breadth_rsi_200d is None or breadth_rsi_200d >= 50.0)
        and (sector_median_rsi_50d is None or sector_median_rsi_50d >= 48.0)
    )

    if stock_bullish and breadth_bullish:
        return "Macro Tailwind"
    if stock_bullish and not breadth_bullish:
        return "Relative Strength Leader"
    if not stock_bullish and not breadth_bullish:
        return "Macro Headwind"
    return "Mixed / Neutral"


def detect_rsi_divergence(
    price_new_high_20d: bool = False,
    rsi_14d_lower_high: bool = False,
    price_new_low_20d: bool = False,
    rsi_14d_higher_low: bool = False,
) -> str:
    """Flag basic price-vs-RSI divergence when optional context flags are supplied."""
    if price_new_high_20d and rsi_14d_lower_high:
        return "Bearish Divergence"
    if price_new_low_20d and rsi_14d_higher_low:
        return "Bullish Divergence"
    return "None"


def evaluate_signal_quality(
    row: dict[str, Any],
    sector_median_rsi_50d: float | None = None,
    breadth_50d_falling: bool = False,
) -> tuple[str, str]:
    """Apply noise and superficial signal filters.

    Returns:
        (signal_quality, ignored_reason)
    """
    reasons: list[str] = []

    data_status = str(row.get("Data_Status") or "OK")
    bars_available = _to_float(row.get("Bars_Available"))
    if data_status in {"Missing", "Insufficient History"} or (
        bars_available is not None and bars_available < MIN_HISTORY_BARS
    ):
        reasons.append("Insufficient History (<250 bars or missing data)")

    rsi_14d = _to_float(row.get("RSI 14d"))
    rsi_20d = _to_float(row.get("RSI 20d"))
    rsi_50d = _to_float(row.get("RSI 50d"))
    rsi_200d = _to_float(row.get("RSI 200d"))
    spread_50_200 = _to_float(row.get("Spread_50_200"))
    if spread_50_200 is None and rsi_50d is not None and rsi_200d is not None:
        spread_50_200 = rsi_50d - rsi_200d

    slope_50d_5d = _to_float(row.get("Slope_50d_5d"))
    slope_200d_10d = _to_float(row.get("Slope_200d_10d"))
    intercept_event = str(row.get("Intercept_Event") or "None")
    event_flag = str(row.get("Event_Flag") or "").strip()

    # 1. 50-line chop trap
    if (
        spread_50_200 is not None
        and abs(spread_50_200) < CHOP_SPREAD_MAX
        and rsi_50d is not None
        and rsi_200d is not None
        and CHOP_MIN <= rsi_50d <= CHOP_MAX
        and CHOP_MIN <= rsi_200d <= CHOP_MAX
    ):
        reasons.append("50-line chop trap (|50d-200d| < 2.5 inside 47.5-52.5)")

    # 2. One-day whipsaw on fresh 50d/200d cross with tiny spread & flat/opposing 5d slope
    if (
        intercept_event in {"50d_cross_above_200d", "50d_cross_below_200d"}
        and spread_50_200 is not None
        and abs(spread_50_200) <= 0.5
        and slope_50d_5d is not None
        and abs(slope_50d_5d) < 0.5
    ):
        reasons.append("One-day whipsaw / minimal spread & slope follow-through")

    # 3. Single-shock 14d distortion while 20d stays neutral
    if (
        rsi_14d is not None
        and (rsi_14d < 30.0 or rsi_14d > 70.0)
        and rsi_20d is not None
        and 45.0 <= rsi_20d <= 55.0
    ):
        suffix = f" ({event_flag})" if event_flag else ""
        reasons.append(f"Single-shock 14d extreme while 20d stays neutral{suffix}")

    # 4. Dead-cat bullish cross below 42 with falling 200d anchor
    if (
        intercept_event == "50d_cross_above_200d"
        and rsi_50d is not None
        and rsi_50d < 42.0
        and slope_200d_10d is not None
        and slope_200d_10d < -0.5
    ):
        reasons.append("Dead-cat cross (<42 with falling 200d baseline)")

    # 5. Lone-wolf bullish cross against weak sector & falling macro breadth
    if (
        intercept_event == "50d_cross_above_200d"
        and sector_median_rsi_50d is not None
        and sector_median_rsi_50d < 45.0
        and breadth_50d_falling
    ):
        reasons.append("Lone-wolf cross against weak sector (<45) & falling breadth")

    if reasons:
        return "Superficial / Noise", " | ".join(reasons)

    abs_spread = abs(spread_50_200) if spread_50_200 is not None else 0.0
    if abs_spread >= HIGH_CONVICTION_SPREAD:
        return "High Conviction", ""
    if abs_spread >= EARLY_WATCH_SPREAD or intercept_event in {
        "50d_cross_above_200d",
        "50d_cross_below_200d",
    }:
        return "Early / Watch", ""

    return "Early / Watch", ""


def enrich_ticker_row(
    row: dict[str, Any],
    spy_rsi: dict[str, Any] | None = None,
    breadth_context: dict[str, Any] | None = None,
    sector_median_rsi_50d: float | None = None,
) -> dict[str, Any]:
    """Enrich a single constituent RSI record with spreads, intercepts, and signals."""
    enriched = dict(row)
    spy_map = spy_rsi if isinstance(spy_rsi, dict) else {}
    b_ctx = breadth_context if isinstance(breadth_context, dict) else {}

    rsi_14d = _to_float(enriched.get("RSI 14d"))
    rsi_20d = _to_float(enriched.get("RSI 20d"))
    rsi_50d = _to_float(enriched.get("RSI 50d"))
    rsi_200d = _to_float(enriched.get("RSI 200d"))

    rsi_50d_prev = _to_float(enriched.get("RSI_50d_prev"))
    rsi_200d_prev = _to_float(enriched.get("RSI_200d_prev"))
    rsi_14d_prev = _to_float(enriched.get("RSI_14d_prev"))
    rsi_20d_prev = _to_float(enriched.get("RSI_20d_prev"))

    spy_14d = _to_float(spy_map.get("14d"))
    spy_20d = _to_float(spy_map.get("20d"))
    spy_50d = _to_float(spy_map.get("50d"))
    spy_200d = _to_float(spy_map.get("200d"))

    if enriched.get("vs SPY") is None and None not in (rsi_14d, spy_14d):
        enriched["vs SPY"] = _round_opt(rsi_14d - spy_14d, 1)
    if enriched.get("vs SPY 20d") is None and None not in (rsi_20d, spy_20d):
        enriched["vs SPY 20d"] = _round_opt(rsi_20d - spy_20d, 1)
    if enriched.get("vs SPY 50d") is None and None not in (rsi_50d, spy_50d):
        enriched["vs SPY 50d"] = _round_opt(rsi_50d - spy_50d, 1)
    if enriched.get("vs SPY 200d") is None and None not in (rsi_200d, spy_200d):
        enriched["vs SPY 200d"] = _round_opt(rsi_200d - spy_200d, 1)

    if enriched.get("Spread_14_50") is None and None not in (rsi_14d, rsi_50d):
        enriched["Spread_14_50"] = _round_opt(rsi_14d - rsi_50d, 1)
    if enriched.get("Spread_50_200") is None and None not in (rsi_50d, rsi_200d):
        enriched["Spread_50_200"] = _round_opt(rsi_50d - rsi_200d, 1)

    slope_50d_5d = _to_float(enriched.get("Slope_50d_5d"))
    slope_200d_10d = _to_float(enriched.get("Slope_200d_10d"))

    intercept_event, intercept_level, intercept_why = detect_intercept(
        rsi_50d=rsi_50d,
        rsi_50d_prev=rsi_50d_prev,
        rsi_200d=rsi_200d,
        rsi_200d_prev=rsi_200d_prev,
        rsi_14d=rsi_14d,
        rsi_14d_prev=rsi_14d_prev,
        rsi_20d=rsi_20d,
        rsi_20d_prev=rsi_20d_prev,
        slope_50d_5d=slope_50d_5d,
        slope_200d_10d=slope_200d_10d,
    )
    intercept_meta = get_intercept_definition(intercept_event)
    enriched["Intercept_Event"] = intercept_event
    enriched["Intercept_Level"] = intercept_level
    enriched["Intercept_Why"] = intercept_why
    enriched["Intercept_Title"] = intercept_meta["title"]
    enriched["Intercept_Tactical_Use"] = intercept_meta["tactical_use"]

    signal_tag = classify_signal_tag(rsi_14d, rsi_20d, rsi_50d, rsi_200d)
    if signal_tag not in SIGNAL_DEFINITIONS:
        signal_tag = "Mixed / Transitional"
    sig_def = SIGNAL_DEFINITIONS.get(signal_tag) or get_signal_definition(signal_tag)
    enriched["Signal_Tag"] = signal_tag
    enriched["Signal_Title"] = sig_def.title
    enriched["Signal_Summary"] = enriched.get("Signal_Summary") or sig_def.default_summary
    enriched["Signal_Action"] = enriched.get("Signal_Action") or sig_def.default_action
    enriched["Signal_Tactical_Use"] = sig_def.tactical_use

    enriched["Breadth_Alignment"] = classify_breadth_alignment(
        rsi_50d=rsi_50d,
        rsi_200d=rsi_200d,
        vs_spy_14d=_to_float(enriched.get("vs SPY")),
        breadth_rsi_50d=_to_float(b_ctx.get("rsi_50d")),
        breadth_rsi_200d=_to_float(b_ctx.get("rsi_200d")),
        sector_median_rsi_50d=sector_median_rsi_50d,
    )

    enriched["Divergence_Flag"] = detect_rsi_divergence(
        price_new_high_20d=bool(enriched.get("Price_New_High_20d", False)),
        rsi_14d_lower_high=bool(enriched.get("RSI_14d_Lower_High", False)),
        price_new_low_20d=bool(enriched.get("Price_New_Low_20d", False)),
        rsi_14d_higher_low=bool(enriched.get("RSI_14d_Higher_Low", False)),
    )

    quality, ignored_reason = evaluate_signal_quality(
        enriched,
        sector_median_rsi_50d=sector_median_rsi_50d,
        breadth_50d_falling=bool(b_ctx.get("breadth_50d_falling", False)),
    )
    enriched["Signal_Quality"] = quality
    enriched["Ignored_Reason"] = ignored_reason

    return enriched


def enrich_universe_rows(
    rows: list[dict[str, Any]],
    spy_rsi: dict[str, Any] | None = None,
    breadth_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Enrich all constituent rows, computing sector 50d RSI medians for context."""
    sector_vals: dict[str, list[float]] = {}
    for r in rows:
        sec = str(r.get("Sector") or "Unknown")
        v50 = _to_float(r.get("RSI 50d"))
        if v50 is not None:
            sector_vals.setdefault(sec, []).append(v50)

    sector_medians: dict[str, float] = {}
    for sec, vals in sector_vals.items():
        s_vals = sorted(vals)
        mid = len(s_vals) // 2
        if len(s_vals) % 2 == 1:
            sector_medians[sec] = s_vals[mid]
        else:
            sector_medians[sec] = (s_vals[mid - 1] + s_vals[mid]) / 2.0

    return [
        enrich_ticker_row(
            r,
            spy_rsi=spy_rsi,
            breadth_context=breadth_context,
            sector_median_rsi_50d=sector_medians.get(str(r.get("Sector") or "Unknown")),
        )
        for r in rows
    ]