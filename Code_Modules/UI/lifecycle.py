#!/usr/bin/env python3
"""
ui/lifecycle.py — Streamlit rendering for Gate 3 (Execution),
Gate 4 (Monitoring), and Gate 5 (Exit Triggers).
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from config import (
    COPPER_CAP_PCT,
    ENTRY_ANCHOR,
    ENTRY_TOLERANCE_PCT,
    EXIT_RULES,
    MIN_SIZE_PCT,
    NOT_EXIT_TRIGGERS,
    PHASE_ENTRY_DAYS,
    PHASE_ROTATION_DAYS,
    get_phase,
)


def _normalize_copper_cap(cap_value: float | int) -> float:
    """Convert COPPER_CAP_PCT (e.g., 70 or 0.70) into a multiplier in (0, 1]."""
    val = float(cap_value)
    ratio = val / 100.0 if val > 1.0 else val
    return max(0.0, min(1.0, ratio))


# ═══════════════════════════════════════════════════════════════
# GATE 3 — EXECUTION
# ═══════════════════════════════════════════════════════════════

def render_gate3(
    gate2_result: dict,
    size_multiplier: float = 1.0,
    full_df: pd.DataFrame | None = None,
) -> dict:
    """Render Gate 3 execution controls and position sizing."""
    st.subheader("Gate 3 — Execution & Sizing")

    c1, c2, c3 = st.columns(3)

    with c1:
        copper_confirm = st.selectbox(
            "Copper/Gold ratio confirmation",
            ["Rising → full size", "Falling → cap at 70%"],
            key="g3_copper",
        )

    with c2:
        confidence = st.slider("Confidence Level (Annie Duke)", 0, 100, 70, key="g3_conf")

    with c3:
        entry_price = st.number_input(
            f"Entry price ({ENTRY_ANCHOR} ±{ENTRY_TOLERANCE_PCT}%)",
            value=0.0,
            step=0.01,
            format="%.2f",
            key="g3_entry",
        )

    copper_cap = _normalize_copper_cap(COPPER_CAP_PCT) if copper_confirm.startswith("Falling") else 1.0
    raw_base = gate2_result.get("size", gate2_result.get("size_pct", 0)) if isinstance(gate2_result, dict) else 0
    base_size = max(0.0, min(100.0, float(raw_base or 0)))
    clamped_multiplier = max(0.0, float(size_multiplier))

    computed_size = base_size * clamped_multiplier * copper_cap * (confidence / 100.0)
    final_size = int(round(max(0.0, min(100.0, computed_size))))

    if base_size < MIN_SIZE_PCT:
        st.warning(f"⚠️ Base size ({base_size:.0f}%) is below minimum threshold ({MIN_SIZE_PCT}%).")

    st.success(f"✅ Recommended Deployment: **{final_size}%** of intended max position.")
    st.caption(
        f"Base: {base_size:.0f}% × Regime: {clamped_multiplier:.0%} × "
        f"Copper: {copper_cap:.0%} × Confidence: {confidence}%"
    )

    buy_list: list[str] = []
    avoid_list: list[str] = []
    if isinstance(full_df, pd.DataFrame) and not full_df.empty and "Ticker" in full_df.columns:
        if "RSI 14d" in full_df.columns:
            rsi_s = pd.to_numeric(full_df["RSI 14d"], errors="coerce")
            buy_list = full_df.loc[rsi_s < 25, "Ticker"].dropna().tolist()
            avoid_list = full_df.loc[rsi_s > 75, "Ticker"].dropna().tolist()
        else:
            buy_list = full_df["Ticker"].dropna().tolist()

    buy_disp = ", ".join(f"`{t}`" for t in buy_list[:8]) or "*None currently meeting criteria*"
    avoid_disp = ", ".join(f"`{t}`" for t in avoid_list[:8]) or "*None*"

    st.markdown(f"**BUY Targets:** {buy_disp}")
    st.markdown(f"**AVOID Targets:** {avoid_disp}")
    st.caption(f"Scale in over 2–3 weeks. Entry anchor target: {ENTRY_ANCHOR} ±{ENTRY_TOLERANCE_PCT}%.")

    return {
        "final_size": final_size,
        "copper_confirm": copper_confirm,
        "confidence": confidence,
        "entry_price": entry_price,
    }


# ═══════════════════════════════════════════════════════════════
# GATE 4 — MONITORING
# ═══════════════════════════════════════════════════════════════

def render_gate4(entry_date: datetime | None = None) -> dict:
    """Render Gate 4 portfolio monitoring lifecycle phases."""
    st.subheader("Gate 4 — Position Monitoring Phases")

    if entry_date:
        phase = get_phase(entry_date)
        days_in = max(0, (datetime.now() - entry_date).days)
        st.info(f"Current Phase: **{phase}** ({days_in} days since entry)")
    else:
        phase = "Days 1–14 (Entry)"
        days_in = 0

    c1, c2, c3 = st.columns(3)
    with c1:
        active = "🔵 **ACTIVE**" if days_in <= PHASE_ENTRY_DAYS else ""
        st.markdown(
            f"**Days 1–14 (Entry)** {active}\n"
            "- Gate 2 daily checks\n"
            "- 20/50 MA on holdings\n"
            "- Ignore Gate 1"
        )
    with c2:
        active = "🔵 **ACTIVE**" if PHASE_ENTRY_DAYS < days_in <= PHASE_ROTATION_DAYS else ""
        st.markdown(
            f"**Days 15–45 (Rotation)** {active}\n"
            "- Momentum RSI + Factor V\n"
            "- Mag7 50d alignment\n"
            "- Rotate, do not exit"
        )
    with c3:
        active = "🔵 **ACTIVE**" if days_in > PHASE_ROTATION_DAYS else ""
        st.markdown(
            f"**Days 46+ (Hold)** {active}\n"
            "- Gate 1 checks only\n"
            "- Mechanical stop tracking\n"
            "- Ignore Gate 2"
        )

    return {"phase": phase, "days_in": days_in}


# ═══════════════════════════════════════════════════════════════
# GATE 5 — EXIT
# ═══════════════════════════════════════════════════════════════

def render_gate5() -> dict:
    """Render Gate 5 exit rules and psychological sanity check."""
    st.subheader("Gate 5 — Exit Triggers & Sanity Guardrails")

    c1, c2 = st.columns(2)
    with c1:
        rule1 = EXIT_RULES["thesis_broken"]
        st.markdown(f"**EXIT 1: {rule1['description']}**\n→ {rule1['action']}")
    with c2:
        rule2 = EXIT_RULES["mechanical_stop"]
        st.markdown(f"**EXIT 2: {rule2['description']}**\n→ {rule2['action']}")

    partial_rule = EXIT_RULES["partial_stop"]
    st.markdown(f"**PARTIAL: {partial_rule['description']}**\n→ {partial_rule['action']}")

    st.markdown("**🧠 Exit Sanity Check (Things that are NOT exits)**")
    cols = st.columns(4)
    checks: list[bool] = []
    for i, trigger in enumerate(NOT_EXIT_TRIGGERS):
        with cols[i % 4]:
            checks.append(st.checkbox(trigger, key=f"g5_not_{i}"))

    if any(checks):
        st.warning("⚠️ Warning: These are **NOT** exit triggers per the framework. Stay the course.")

    return {"sanity_checks": checks}