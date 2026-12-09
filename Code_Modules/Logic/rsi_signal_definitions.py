#!/usr/bin/env python3

# Looks at the individual tickers RSI

"""
Code_Modules/Logic/rsi_signal_definitions.py

Single source of truth for multi-timeframe S&P 500 ticker RSI signals,
crossover ("intercept") definitions, SPY-relative spread zones, quality
tiers, and noise/ignore rules.

Shared by:
  - Code_Modules/Logic/ticker_rsi_signals.py (signal classification & metadata)
  - Streamlit UI modules (hover tooltips, inspector card, signal & noise guide)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SignalDefinition:
    key: str
    category: str
    title: str
    plain_meaning: str
    why_it_happens: str
    tactical_use: str
    when_to_ignore: str
    default_summary: str
    default_action: str
    tooltip: str


# ---------------------------------------------------------------------------
# 1. RSI TIMEFRAME WINDOWS & HORIZON MEANINGS
# ---------------------------------------------------------------------------
WINDOW_DEFINITIONS: dict[str, dict[str, Any]] = {
    "14d": {
        "label": "14d RSI (Tactical Swing)",
        "approx_horizon": "~3 trading weeks",
        "oversold_threshold": 30.0,
        "overbought_threshold": 70.0,
        "meaning": (
            "Measures immediate short-term buying or selling exhaustion. Useful for "
            "tactical entry/exit timing, not standalone structural trend direction."
        ),
        "tooltip": (
            "14d RSI (~3 weeks): Tactical swing momentum. <30 is oversold, >70 is "
            "overbought; evaluate alongside 50d/200d before acting."
        ),
    },
    "20d": {
        "label": "20d RSI (Monthly Cycle)",
        "approx_horizon": "~1 trading month",
        "oversold_threshold": 35.0,
        "overbought_threshold": 65.0,
        "meaning": (
            "Smooths single-week news noise to distinguish a one-day spike or gap "
            "from a genuine multi-week momentum swing."
        ),
        "tooltip": (
            "20d RSI (~1 month): Monthly cycle momentum. Confirms whether a 14d "
            "move has multi-week follow-through or is a short-lived shock."
        ),
    },
    "50d": {
        "label": "50d RSI (Intermediate Trend)",
        "approx_horizon": "~1 quarter",
        "oversold_threshold": 40.0,
        "overbought_threshold": 60.0,
        "meaning": (
            "Tracks intermediate quarterly sponsorship and bridges fast 14d/20d "
            "swings with the long-term 200d baseline."
        ),
        "tooltip": (
            "50d RSI (~1 quarter): Intermediate trend gauge and primary crossover "
            "line against 200d RSI."
        ),
    },
    "200d": {
        "label": "200d RSI (Secular Baseline)",
        "approx_horizon": "~10 months",
        "bull_min": 52.0,
        "neutral_range": (48.0, 52.0),
        "bear_max": 48.0,
        "meaning": (
            "Defines the underlying structural regime: >52 favors buying dips, "
            "48-52 is transitional/neutral, and <48 signals structural weakness "
            "where rallies often face supply."
        ),
        "tooltip": (
            "200d RSI (~10 months): Long-term baseline (>52 bull, 48-52 neutral, "
            "<48 bear/distribution)."
        ),
    },
}


# ---------------------------------------------------------------------------
# 2. COMPOSITE MULTI-TIMEFRAME SIGNAL TAGS (Signal_Tag)
# ---------------------------------------------------------------------------
SIGNAL_DEFINITIONS: dict[str, SignalDefinition] = {
    "Full Bullish Stack": SignalDefinition(
        key="Full Bullish Stack",
        category="composite_state",
        title="Full Bullish Stack (14d > 20d > 50d > 200d)",
        plain_meaning=(
            "Short-, intermediate-, and long-term RSI readings are stacked in "
            "ascending order with 50d and 200d above 50, showing aligned upside "
            "momentum across timeframes."
        ),
        why_it_happens=(
            "Recent up-days are lifting faster windows ahead of slower ones while "
            "50d and 200d baselines remain constructive above the 50 midline."
        ),
        tactical_use=(
            "Favor trend-continuation or pullback entries aligned with broader "
            "regime and risk limits; avoid shorting into a clean bullish stack."
        ),
        when_to_ignore=(
            "Watch for short-term exhaustion if 14d RSI spikes above 75-80 after "
            "an extended vertical run; wait for a controlled reset if stretched."
        ),
        default_summary="Aligned upside stack across 14d/20d/50d/200d with 50d & 200d > 50",
        default_action="Trend-follow or buy controlled pullbacks within risk rules",
        tooltip="All four RSI windows ordered bullishly with 50d and 200d above 50.",
    ),
    "Full Bearish Stack": SignalDefinition(
        key="Full Bearish Stack",
        category="composite_state",
        title="Full Bearish Stack (14d < 20d < 50d < 200d)",
        plain_meaning=(
            "Faster RSI windows sit below slower windows with 50d and 200d below "
            "50, indicating persistent downward pressure across horizons."
        ),
        why_it_happens=(
            "Sustained selling pressure has pulled tactical swings lower and "
            "eroded both quarterly (50d) and long-term (200d) momentum."
        ),
        tactical_use=(
            "Avoid automatic bottom-fishing on a single 14d dip; wait for trend "
            "stabilization and higher lows before committing capital."
        ),
        when_to_ignore=(
            "Do not treat a brief 14d bounce inside a bearish stack as a confirmed "
            "trend reversal until 50d and breadth stabilize."
        ),
        default_summary="Bearish cascade across 14d/20d/50d/200d with 50d & 200d < 50",
        default_action="Stand aside or avoid catching falling knives until trend repairs",
        tooltip="All four RSI windows ordered bearishly with 50d and 200d below 50.",
    ),
    "Pullback in Uptrend": SignalDefinition(
        key="Pullback in Uptrend",
        category="composite_state",
        title="Tactical Pullback in Uptrend",
        plain_meaning=(
            "Short-term RSI (14d) has pulled back into an oversold/reset zone "
            "while 50d and 200d RSI remain above 50, signaling temporary weakness "
            "inside an intact uptrend."
        ),
        why_it_happens=(
            "Near-term profit-taking or a localized dip occurred while the broader "
            "intermediate and long-term trend structure stays above 50."
        ),
        tactical_use=(
            "High-priority watch/entry zone once 14d/20d stops falling, provided "
            "fundamentals and catalyst context remain sound."
        ),
        when_to_ignore=(
            "Ignore or flag caution if driven by a thesis-breaking catalyst or if "
            "50d/200d RSI are rolling over below 50."
        ),
        default_summary="Short-term RSI dip inside an intact 50d/200d uptrend (> 50)",
        default_action="Watch for 14d/20d stabilization for mean-reversion entry",
        tooltip="14d RSI washed out/pulling back while 50d and 200d stay above 50.",
    ),
    "Counter-Trend Bounce": SignalDefinition(
        key="Counter-Trend Bounce",
        category="composite_state",
        title="Counter-Trend Bounce in Downtrend",
        plain_meaning=(
            "Short-term RSI (14d) is elevated/overbought while 50d and 200d RSI "
            "remain below 48, indicating a relief rally inside a weaker broader trend."
        ),
        why_it_happens=(
            "Oversold short-covering or a sharp bounce lifted 14d RSI faster than "
            "the depressed 50d and 200d baselines."
        ),
        tactical_use=(
            "Treat as a rally into potential overhead resistance rather than a "
            "confirmed long-term bull regime."
        ),
        when_to_ignore=(
            "Re-evaluate if 50d RSI reclaims 50+ with positive slope and broad "
            "sector/market breadth confirmation."
        ),
        default_summary="Short-term bounce while 50d and 200d remain below 48",
        default_action="Fade or stay cautious; wait for structural trend repair",
        tooltip="14d RSI elevated while 50d and 200d remain below 48.",
    ),
    "Compression / Coil": SignalDefinition(
        key="Compression / Coil",
        category="composite_state",
        title="Multi-Horizon Compression / Coil",
        plain_meaning=(
            "All four RSI windows (14d, 20d, 50d, 200d) have converged within a "
            "tight band (<= 4.0 RSI points), signaling momentum equilibrium ahead "
            "of a potential directional expansion."
        ),
        why_it_happens=(
            "Short-, medium-, and long-term momentum readings have compressed toward "
            "a common level as price consolidates."
        ),
        tactical_use=(
            "Watch for the breakout direction and volume/breadth confirmation "
            "rather than anticipating direction before expansion begins."
        ),
        when_to_ignore=(
            "Avoid treating tight convergence near 47.5-52.5 chop as a directional "
            "signal until a clean spread and slope emerge."
        ),
        default_summary="14d/20d/50d/200d RSI compressed within <= 4.0 points",
        default_action="Monitor for directional expansion and confirmation",
        tooltip="Spread across 14d, 20d, 50d, and 200d RSI is <= 4.0 points.",
    ),
    "Mixed / Transitional": SignalDefinition(
        key="Mixed / Transitional",
        category="composite_state",
        title="Mixed / Transitional Multi-Timeframe Posture",
        plain_meaning=(
            "The four RSI windows are neither cleanly stacked nor tightly coiled, "
            "reflecting transition or mixed momentum across horizons."
        ),
        why_it_happens=(
            "Shorter and longer RSI lookbacks are reacting differently to recent "
            "price swings and older lookback roll-offs."
        ),
        tactical_use=(
            "Check 50d vs. 200d spread, slopes, and SPY-relative positioning before "
            "taking high-conviction directional exposure."
        ),
        when_to_ignore=(
            "Treat low-conviction transitional readings as lower priority than "
            "aligned or confirmed setups."
        ),
        default_summary="Mixed RSI alignment across 14d, 20d, 50d, and 200d",
        default_action="Wait for clearer alignment or crossover confirmation",
        tooltip="RSI horizons are in transition without a pure stack or coil.",
    ),
}


# ---------------------------------------------------------------------------
# 3. INTERCEPT (CROSSOVER) DEFINITIONS & LEVEL INTERPRETATION
# ---------------------------------------------------------------------------
INTERCEPT_DEFINITIONS: dict[str, dict[str, str]] = {
    "50d_cross_above_200d": {
        "title": "50d RSI Crossed Above 200d RSI (Bullish Regime Cross)",
        "plain_meaning": (
            "Intermediate quarterly RSI moved above the 200d baseline, signaling "
            "improving medium-term momentum relative to the long-term trend."
        ),
        "why_it_happens": (
            "Recent gains or stronger relative bars over the 50-day window "
            "outpaced the slower 200-day average."
        ),
        "tactical_use": (
            "Strongest when 200d slope is non-negative, cross occurs near/above "
            "50, and breadth supports the move; cautious if 200d is plunging."
        ),
        "when_to_ignore": (
            "Ignore micro-crossovers inside 47.5-52.5 chop, 1-day whipsaws with "
            "tiny spreads, or dead-cat crosses below 42 with a falling 200d."
        ),
    },
    "50d_cross_below_200d": {
        "title": "50d RSI Crossed Below 200d RSI (Bearish Regime Cross)",
        "plain_meaning": (
            "Intermediate quarterly RSI fell below the 200d baseline, signaling "
            "weakening medium-term momentum relative to the long-term trend."
        ),
        "why_it_happens": (
            "Recent weakness or rolling-off gains over the 50-day window pulled "
            "50d RSI beneath the slower 200d line."
        ),
        "tactical_use": (
            "Most concerning below 50 with weak breadth; less severe if cooling "
            "from elevated levels (>60) while 200d remains healthy."
        ),
        "when_to_ignore": (
            "Ignore tiny chop-zone flips inside 47.5-52.5 or single-session "
            "whipsaws without follow-through."
        ),
    },
    "20d_cross_50d": {
        "title": "20d RSI Crossed 50d RSI (Swing-to-Trend Cross)",
        "plain_meaning": (
            "Monthly momentum crossed the quarterly 50d RSI line, marking a "
            "shift between short-term swing pace and intermediate trend."
        ),
        "why_it_happens": (
            "A multi-week push or pullback shifted the 20d window past the 50d "
            "intermediate reading."
        ),
        "tactical_use": (
            "Use as an intermediate timing cue alongside the 50d/200d regime."
        ),
        "when_to_ignore": (
            "Do not treat a 20d/50d cross alone as a secular regime change."
        ),
    },
    "14d_cross_20d": {
        "title": "14d RSI Crossed 20d RSI (Tactical Intercept)",
        "plain_meaning": (
            "Tactical 14d RSI crossed the 20d window, capturing a short-term "
            "swing inflection."
        ),
        "why_it_happens": (
            "Recent 14-day gains or losses shifted faster than the 20-day window."
        ),
        "tactical_use": (
            "Use for fine-tuning entry/exit timing once 50d/200d context is clear."
        ),
        "when_to_ignore": (
            "Ignore standalone 14d/20d crosses for structural trend decisions."
        ),
    },
    "None": {
        "title": "No Fresh Intercept",
        "plain_meaning": "No new RSI window crossover occurred on the latest bar.",
        "why_it_happens": "Faster and slower RSI lines maintained their prior ordering.",
        "tactical_use": "Rely on existing trend stack, SPY spread, and regime rules.",
        "when_to_ignore": "N/A",
    },
}

INTERCEPT_LEVEL_GUIDANCE: dict[str, str] = {
    "bullish_below_45": "Crossing UP below 45: Early capitulation recovery / base attempt.",
    "bullish_above_50": "Crossing UP above 50: Confirmed momentum expansion into positive territory.",
    "bearish_above_60": "Crossing DOWN above 60: Loss of upside acceleration / distribution.",
    "bearish_below_50": "Crossing DOWN below 50: Structural breakdown into weaker territory.",
}


# ---------------------------------------------------------------------------
# 4. VS SPY SPREAD ZONES & QUALITY TIERS
# ---------------------------------------------------------------------------
VS_SPY_ZONES: dict[str, dict[str, str]] = {
    "acute_washout_in_leader": {
        "label": "Acute Washout vs. SPY",
        "meaning": (
            "Sharp negative 14d spread vs. SPY while longer-term positioning is "
            "not deeply broken—often points to a stock-specific shock or dip."
        ),
        "action": "Check catalyst/fundamentals and wait for stabilization.",
    },
    "chronic_laggard": {
        "label": "Broad Relative Underperformer",
        "meaning": (
            "Negative spread vs. SPY across multiple horizons, showing persistent "
            "relative weakness against the index."
        ),
        "action": "Exercise caution; avoid assuming automatic mean reversion.",
    },
    "relative_strength_leader": {
        "label": "Relative Strength Leader",
        "meaning": (
            "Positive spread vs. SPY across horizons, indicating stronger "
            "momentum than the S&P 500 benchmark."
        ),
        "action": "Favor watching pullbacks within risk and regime limits.",
    },
    "neutral_vs_spy": {
        "label": "Inline with SPY",
        "meaning": "RSI is roughly in line with the S&P 500 on the evaluated window.",
        "action": "Use trend stack, intercepts, and breadth for context.",
    },
}

QUALITY_TIER_DEFINITIONS: dict[str, dict[str, str]] = {
    "High Conviction": {
        "title": "High Conviction",
        "description": (
            "Meaningful 50d/200d spread (>= 3.5 pts) outside the 47.5-52.5 chop "
            "zone with supportive slopes and breadth alignment."
        ),
        "tooltip": "High Conviction: |Spread_50_200| >= 3.5 outside chop zone with aligned slopes/breadth.",
    },
    "Early / Watch": {
        "title": "Early / Watch",
        "description": (
            "Developing spread (2.0-3.5 pts) or a fresh crossover awaiting "
            "follow-through confirmation."
        ),
        "tooltip": "Early / Watch: Developing spread (2.0-3.5) or fresh cross awaiting confirmation.",
    },
    "Superficial / Noise": {
        "title": "Superficial / Noise",
        "description": (
            "Filtered out due to 50-line chop, 1-day whipsaw, single-bar shock, "
            "falling-200d trap, macro/sector divergence, or insufficient history."
        ),
        "tooltip": "Superficial / Noise: Flagged by noise/ignore rules; see Ignored_Reason.",
    },
}

COLUMN_TOOLTIPS: dict[str, str] = {
    "Ticker": "S&P 500 constituent ticker symbol.",
    "Sector": "GICS sector classification.",
    "Close": "Latest adjusted closing price used for RSI calculations.",
    "RSI 14d": WINDOW_DEFINITIONS["14d"]["tooltip"],
    "vs SPY": "Ticker RSI 14d minus SPY RSI 14d (negative = weaker than SPY).",
    "RSI 20d": WINDOW_DEFINITIONS["20d"]["tooltip"],
    "vs SPY 20d": "Ticker RSI 20d minus SPY RSI 20d.",
    "RSI 50d": WINDOW_DEFINITIONS["50d"]["tooltip"],
    "vs SPY 50d": "Ticker RSI 50d minus SPY RSI 50d.",
    "RSI 200d": WINDOW_DEFINITIONS["200d"]["tooltip"],
    "vs SPY 200d": "Ticker RSI 200d minus SPY RSI 200d.",
    "Spread_50_200": "RSI 50d minus RSI 200d (positive = 50d above 200d).",
    "Days_In_Current_Regime": "Consecutive trading days RSI 50d has stayed above or below RSI 200d.",
    "Intercept_Event": "Recent crossover between RSI windows (e.g., 50d above/below 200d).",
    "Intercept_Level": "Approximate RSI level where the crossover occurred.",
    "Intercept_Why": "Plain-English explanation of why the crossover/spread formed.",
    "Signal_Tag": "Composite multi-timeframe RSI state.",
    "Signal_Summary": "Concise plain-English summary of the ticker's signal.",
    "Signal_Action": "Suggested action or watch condition based on the signal.",
    "Signal_Quality": "Quality tier: High Conviction, Early / Watch, or Superficial / Noise.",
    "Breadth_Alignment": "Alignment between ticker RSI posture and macro/sector breadth.",
    "Ignored_Reason": "Reason a signal was classified as superficial/noise or filtered out.",
    "Data_Status": "Pipeline data coverage status (OK, Partial_History, Stale, Missing).",
}


def get_signal_definition(tag: str) -> SignalDefinition:
    """Return the SignalDefinition for a given Signal_Tag, defaulting safely."""
    if tag in SIGNAL_DEFINITIONS:
        return SIGNAL_DEFINITIONS[tag]
    return SIGNAL_DEFINITIONS["Mixed / Transitional"]


def get_intercept_definition(event_key: str) -> dict[str, str]:
    """Return intercept metadata for a given event key, defaulting to 'None'."""
    return INTERCEPT_DEFINITIONS.get(event_key, INTERCEPT_DEFINITIONS["None"])