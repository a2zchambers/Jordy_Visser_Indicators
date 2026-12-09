#!/usr/bin/env python3
"""
ui/gates.py — Streamlit rendering for Gate 0 through Gate 5.
Each function renders inputs, evaluates logic, and returns a dict.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from Code_Modules.Logic.signals import gate1_status, gate2_score, get_breadth_signal
from Code_Modules.Utilis.helpers import current_streak, log_reading
from config import (
    BAA_RED_BPS,
    BREADTH_RSI_BUY,
    BREADTH_RSI_REDUCE,
    BREADTH_RSI_SCALE,
    BREADTH_RSI_TRIM,
    CONFLUENCE_BONUS,
    COPPER_CAP_PCT,
    ENTRY_ANCHOR,
    ENTRY_TOLERANCE_PCT,
    EXIT_RULES,
    FACTOR_V_REGIMES,
    HEADERS,
    LOG_FILE,
    MAG7_MIN_PCT,
    MIN_SIZE_PCT,
    NOT_EXIT_TRIGGERS,
    PHASE_ENTRY_DAYS,
    PHASE_ROTATION_DAYS,
    get_phase,
    score_cp,
)

STATE_OPTIONS = ["Green", "Yellow", "Red"]


def _normalize_state(raw_state: object, fallback: str = "Green") -> str:
    if isinstance(raw_state, str):
        title_s = raw_state.strip().capitalize()
        if title_s in STATE_OPTIONS:
            return title_s
    return fallback if fallback in STATE_OPTIONS else "Green"


# ═══════════════════════════════════════════════════════════════
# GATE 0 — REGIME CHECK
# ═══════════════════════════════════════════════════════════════

def render_gate0(test_scenario: dict | None = None, dxy_auto: str | None = None) -> dict:
    """Render Gate 0 inputs. Returns {"passed": bool, ...}"""
    st.subheader("Gate 0 — Regime Check")

    c1, c2, c3, c4 = st.columns(4)
    g0_ts = test_scenario.get("gate0", {}) if isinstance(test_scenario, dict) else {}

    with c1:
        default_mag7 = g0_ts.get("mag7_pct", 55.0)
        mag7_pct = st.number_input(
            "Mag7+NVDA+AVGO % of S&P mkt cap",
            value=float(default_mag7),
            step=0.5,
            format="%.1f",
            key="g0_mag7",
        )

    with c2:
        default_fv = g0_ts.get("fv_regime", "Elevated (new rules)")
        fv_options = list(FACTOR_V_REGIMES.keys())
        fv_display = ["Normalized (old rules)", "Elevated (new rules)"]
        default_idx = 1 if "Elevated" in str(default_fv) else 0
        st.selectbox("Factor V regime", fv_display, index=default_idx, key="g0_fv")
        fv_key = fv_options[default_idx] if "Elevated" in str(default_fv) else "Normalized"

    with c3:
        dxy_options = ["Falling (global risk-on)", "Rising (US-specific)"]
        dxy_idx = 0 if not dxy_auto or "Falling" in str(dxy_auto) else 1
        dxy = st.selectbox("DXY 20-day MA", dxy_options, index=dxy_idx, key="g0_dxy")
        if dxy_auto:
            st.caption(f"Auto: {dxy_auto}")

    with c4:
        default_cu = g0_ts.get("cu_au", "Rising (capex real)")
        cu_au = st.selectbox(
            "Copper/Gold ratio",
            ["Rising (capex real)", "Falling (narrative)"],
            index=0 if "Rising" in str(default_cu) else 1,
            key="g0_cu",
        )

    passed = float(mag7_pct) > MAG7_MIN_PCT
    if not passed:
        st.error(f"⛔ STOP — Mag7+NVDA+AVGO below {MAG7_MIN_PCT}%. Framework not applicable.")
    else:
        st.success("✅ Regime check passed.")

    return {
        "passed": passed,
        "mag7_pct": mag7_pct,
        "fv_regime": fv_key,
        "dxy": dxy,
        "cu_au": cu_au,
    }


# ═══════════════════════════════════════════════════════════════
# GATE 1 — VETO (AND logic)
# ═══════════════════════════════════════════════════════════════

def render_gate1(
    test_scenario: dict | None = None,
    bb_data: dict | None = None,
    spy_auto: float | None = None,
    margin_data: dict | None = None,
    log_df: pd.DataFrame | None = None,
) -> dict:
    """Render Gate 1 inputs. Returns {"passed": bool, "reds": [...], ...}"""
    st.subheader("Gate 1 — Veto (AND logic)")

    c1, c2, c3, c4 = st.columns(4)
    g1_ts = test_scenario.get("gate1", {}) if isinstance(test_scenario, dict) else {}

    with c1:
        default_baas = 520.0
        if g1_ts.get("baas") is not None:
            default_baas = g1_ts["baas"]
        if isinstance(bb_data, dict) and bb_data.get("baas_bps") is not None:
            default_baas = bb_data["baas_bps"]
        baas = st.number_input(
            "BAA spread (bps)",
            value=float(default_baas),
            step=5.0,
            format="%.0f",
            key="g1_baas",
        )
        st.caption(f"🔴 > {BAA_RED_BPS}" if baas > BAA_RED_BPS else f"🟢 < {BAA_RED_BPS}")
        if isinstance(bb_data, dict) and bb_data.get("baas_bps") is not None:
            st.caption(f"Source: Bloomberg {bb_data.get('date', '')}")

    with c2:
        default_claims = g1_ts.get("claims", "Flat/Down")
        claims_trend = st.selectbox(
            "Initial jobless claims",
            ["Flat/Down", "Rising 3+ weeks"],
            index=1 if "Rising" in str(default_claims) else 0,
            key="g1_claims",
        )
        if isinstance(log_df, pd.DataFrame) and not log_df.empty and "claims" in log_df.columns:
            streak = current_streak(log_df, "claims", claims_trend)
            st.caption(f"Streak: {streak} day(s)")

    with c3:
        if g1_ts.get("sp_yoy") is not None:
            sp_yoy = "Positive" if float(g1_ts["sp_yoy"]) > 0 else "Negative"
            st.info(f"Test: SPY YoY = {g1_ts['sp_yoy']}")
        elif spy_auto is not None:
            sp_yoy = "Positive" if float(spy_auto) > 0 else "Negative"
            st.info(f"Auto: SPY YoY = {float(spy_auto):+.1f}%")
        else:
            sp_yoy = st.selectbox("S&P 500 YoY return", ["Positive", "Negative"], key="g1_sp")

    with c4:
        if isinstance(margin_data, dict) and margin_data:
            st.caption(
                f"Auto (EDGAR): **{margin_data.get('aggregate_margin_pct', '?')}%** | "
                f"{margin_data.get('signal', '')}"
            )
            q = margin_data.get("quarters", [])
            t = margin_data.get("trend_pct", [])
            if q and t:
                st.caption(" → ".join(f"{qi}: {ti}%" for qi, ti in zip(q, t) if ti))
            if margin_data.get("stretched"):
                st.warning("⚠️ STRETCHED — margin > 20%. Watch for mean reversion.")

            if "RED" in str(margin_data.get("signal", "")):
                margins_trend = "Declining 3+ months"
                st.caption("🔴 Auto-set to Declining")
            else:
                margins_trend = "Rising"
                st.caption("🟢 Auto-set to Rising")
        else:
            default_margins = g1_ts.get("margins", "Rising")
            margins_trend = st.selectbox(
                "S&P 500 profit margins",
                ["Rising", "Declining 3+ months"],
                index=1 if "Declining" in str(default_margins) else 0,
                key="g1_margins",
            )

    result = gate1_status({
        "baas": baas,
        "claims": claims_trend,
        "sp_yoy": sp_yoy,
        "margins": margins_trend,
    })

    if not result["passed"]:
        st.error(
            f"⛔ STOP — {len(result['reds'])} red signal(s): {', '.join(result['reds'])}. "
            "Do not buy. Re-check in 2 weeks."
        )
    else:
        st.success("✅ All 4 green. Proceed to Gate 2.")

    result.update({
        "baas": baas,
        "claims": claims_trend,
        "sp_yoy": sp_yoy,
        "margins": margins_trend,
    })
    return result


# ═══════════════════════════════════════════════════════════════
# GATE 2 — SCORECARD
# ═══════════════════════════════════════════════════════════════

def render_gate2(
    test_scenario: dict | None = None,
    breadth_data: dict | None = None,
    vix_val: float | None = None,
) -> dict:
    """Render Gate 2 scorecard. Returns {"raw_score": float, "size": int, ...}"""
    st.subheader("Gate 2 — Scorecard")

    ts = test_scenario.get("gate2") if isinstance(test_scenario, dict) and test_scenario.get("gate2") else None

    if isinstance(breadth_data, dict) and breadth_data.get("breadth_rsi") is not None:
        br = float(breadth_data["breadth_rsi"])
        st.metric(
            "Breadth RSI (S&P 500)",
            f"{br}",
            delta=f"{breadth_data.get('trend_5d', '')} over 5d | Advancing: {breadth_data.get('advancing_pct', '?')}%",
            delta_color="inverse" if breadth_data.get("trend_5d") == "Falling" else "normal",
        )
        st.caption(
            f"Last <{BREADTH_RSI_BUY}: {breadth_data.get('last_below_25') or 'N/A in 6mo'} | "
            f"Days since: {breadth_data.get('days_since_below_25') or '—'}"
        )

        signal = get_breadth_signal(br)
        if br < BREADTH_RSI_BUY:
            st.success(f"🔑 BREADTH KEY: RSI {br} < {BREADTH_RSI_BUY} → **{signal}**. Full size.")
        elif br <= BREADTH_RSI_SCALE:
            st.info(
                f"🔑 BREADTH KEY: RSI {br} ({BREADTH_RSI_BUY}–{BREADTH_RSI_SCALE}) → "
                f"**{signal}**. Scale in."
            )
        elif br >= BREADTH_RSI_REDUCE:
            st.error(f"🔑 BREADTH KEY: RSI {br} > {BREADTH_RSI_REDUCE} → **{signal}**. Extremely stretched.")
        elif br >= BREADTH_RSI_TRIM:
            st.warning(
                f"🔑 BREADTH KEY: RSI {br} ({BREADTH_RSI_TRIM}–{BREADTH_RSI_REDUCE}) → "
                f"**{signal}**. Trim if over-allocated."
            )

    def cp_input(label: str, default_state: str = "Green", default_days: int = 1, default_extreme: bool = False):
        c1, c2, c3 = st.columns([2, 1, 1])
        norm_state = _normalize_state(default_state)
        with c1:
            state = st.selectbox(
                label,
                STATE_OPTIONS,
                index=STATE_OPTIONS.index(norm_state),
                key=f"g2_{label}_state",
            )
        with c2:
            days = st.number_input(
                "Days",
                value=int(default_days),
                min_value=1,
                step=1,
                key=f"g2_{label}_days",
            )
        with c3:
            extreme = st.checkbox(
                "Extreme (Z>2σ)",
                value=bool(default_extreme),
                key=f"g2_{label}_extreme",
            )
        return state, int(days), extreme

    cp_defs = [
        ("cp5", "CP5: Inverted Quality (QMJ)"),
        ("cp6", "CP6: Breadth RSI < 25"),
        ("cp7", "CP7: Factor V falling from highs"),
        ("cp8", "CP8: Leveraged Loan rally"),
        ("cp9", "CP9: VIX Skew (6th mo)"),
        ("cp10", "CP10: Momentum RSI W+M > 70"),
    ]

    cp_scores: dict[str, float] = {}
    for cp_id, label in cp_defs:
        cp_cfg = ts.get(cp_id, {}) if isinstance(ts, dict) else {}
        state, days, extreme = cp_input(
            label,
            default_state=cp_cfg.get("state", "Green"),
            default_days=cp_cfg.get("days", 1),
            default_extreme=cp_cfg.get("extreme", False),
        )
        cp_scores[cp_id] = score_cp(state, days, extreme)

    if vix_val is not None:
        st.caption(f"VIX (auto): {float(vix_val):.1f}")

    st.markdown("**⚡ Confluence Check**")
    c1, c2 = st.columns(2)
    with c1:
        confluence_bull = st.checkbox(
            "3+ signals flipped GREEN within 48h?",
            value=bool(test_scenario.get("confluence_bull")) if isinstance(test_scenario, dict) else False,
            key="g2_conf_bull",
        )
    with c2:
        confluence_bear = st.checkbox(
            "3+ signals flipped RED within 48h?",
            value=bool(test_scenario.get("confluence_bear")) if isinstance(test_scenario, dict) else False,
            key="g2_conf_bear",
        )

    if confluence_bear:
        st.error("⚡ ESCALATE — 3+ red flips in 48h. Exit within 24 hours.")
        return {"raw_score": 0, "size": 0, "confluence_bear": True, "cp_scores": cp_scores}

    result = gate2_score({**cp_scores, "confluence_bull": confluence_bull, "confluence_bear": False})

    if result["raw_score"] < 0:
        st.warning("Negative score — consider hedging.")

    st.metric(
        "Adjusted Score",
        f"{result['raw_score']:+.1f}",
        delta=f"→ Position size: {result['size']}%",
    )

    st.markdown("| CP | State | Days | Extreme | Score |")
    st.markdown("|----|-------|------|---------|-------|")
    for cp_id, _label in cp_defs:
        sc = cp_scores[cp_id]
        emoji = "🟢" if sc > 0 else "🔴" if sc < 0 else "🟡"
        st.markdown(f"| {cp_id.upper()} | {emoji} | — | — | {sc:+.1f} |")
    conf_str = f"+{CONFLUENCE_BONUS:.1f}" if confluence_bull else "0.0"
    st.markdown(f"| **Confluence** | | | | {conf_str} |")
    st.markdown(f"| **Total** | | | | **{result['raw_score']:+.1f}** |")

    if isinstance(test_scenario, dict) and test_scenario.get("expected_score") is not None:
        expected = float(test_scenario["expected_score"])
        if abs(result["raw_score"] - expected) < 0.01:
            st.success(f"✅ Test passed: score {result['raw_score']:+.1f} matches expected {expected:+.1f}")
        else:
            st.error(f"❌ Test FAILED: got {result['raw_score']:+.1f}, expected {expected:+.1f}")

    if result["size"] < MIN_SIZE_PCT:
        st.info(f"Below {MIN_SIZE_PCT}% threshold — stay out or partial only.")

    result["cp_scores"] = cp_scores
    result["confluence_bull"] = confluence_bull
    return result


# ═══════════════════════════════════════════════════════════════
# GATE 3 — EXECUTION
# ═══════════════════════════════════════════════════════════════

def render_gate3(
    gate2_result: dict,
    size_multiplier: float = 1.0,
    df: pd.DataFrame | None = None,
    full_df: pd.DataFrame | None = None,
) -> dict:
    """Render Gate 3 execution controls. Returns {"final_size": int, ...}"""
    st.subheader("Gate 3 — Execution")
    target_df = full_df if isinstance(full_df, pd.DataFrame) else df

    c1, c2, c3 = st.columns(3)
    with c1:
        copper_confirm = st.selectbox(
            "Copper/Gold ratio",
            ["Rising → full size", "Falling → cap at 70%"],
            key="g3_copper",
        )
    with c2:
        confidence = st.slider("Confidence (Annie Duke)", 0, 100, 70, key="g3_conf")
    with c3:
        entry_price = st.number_input(
            f"Entry price ({ENTRY_ANCHOR} ±{ENTRY_TOLERANCE_PCT}%)",
            value=0.0,
            step=0.01,
            format="%.2f",
            key="g3_entry",
        )

    cap_ratio = float(COPPER_CAP_PCT) / 100.0 if float(COPPER_CAP_PCT) > 1.0 else float(COPPER_CAP_PCT)
    copper_cap = cap_ratio if copper_confirm.startswith("Falling") else 1.0
    base_size = float(gate2_result.get("size", gate2_result.get("size_pct", 0)) or 0)
    final_size = int(round(base_size * float(size_multiplier) * copper_cap * (confidence / 100.0)))

    st.success(f"✅ Deploy **{final_size}%** of intended max position.")
    st.caption(
        f"Base: {base_size:.0f}% × Regime: {float(size_multiplier):.0%} × "
        f"Copper: {copper_cap:.0%} × Confidence: {confidence}%"
    )

    buy_list: list[str] = []
    avoid_list: list[str] = []
    if isinstance(target_df, pd.DataFrame) and not target_df.empty and "Ticker" in target_df.columns:
        if "RSI 14d" in target_df.columns:
            rsi_s = pd.to_numeric(target_df["RSI 14d"], errors="coerce")
            buy_list = target_df.loc[rsi_s < BREADTH_RSI_BUY, "Ticker"].dropna().tolist()
            avoid_list = target_df.loc[rsi_s > BREADTH_RSI_TRIM, "Ticker"].dropna().tolist()
        else:
            buy_list = target_df["Ticker"].dropna().tolist()

    buy_display = (
        " ".join(f"`{t}`" for t in buy_list[:8]) + (" ..." if len(buy_list) > 8 else "")
        if buy_list
        else "*None currently meeting criteria*"
    )
    avoid_display = (
        " ".join(f"`{t}`" for t in avoid_list[:8]) + (" ..." if len(avoid_list) > 8 else "")
        if avoid_list
        else "*None*"
    )

    st.markdown(f"**BUY:** {buy_display}\n**AVOID:** {avoid_display}")
    st.caption(f"Scale in over 2–3 weeks. Entry anchor: {ENTRY_ANCHOR} ±{ENTRY_TOLERANCE_PCT}%.")

    return {
        "final_size": final_size,
        "copper_confirm": copper_confirm,
        "confidence": confidence,
        "entry_price": entry_price,
    }


# ═══════════════════════════════════════════════════════════════
# GATE 4 & GATE 5 & LOGGING
# ═══════════════════════════════════════════════════════════════

def render_gate4(entry_date: datetime | None = None) -> dict:
    """Render Gate 4 monitoring phases."""
    st.subheader("Gate 4 — Monitoring")

    if entry_date:
        phase = get_phase(entry_date)
        days_in = max(0, (datetime.now() - entry_date).days)
        st.info(f"Current phase: **{phase}** ({days_in} days in)")
    else:
        phase = "Days 1–14 (Entry)"
        days_in = 0

    c1, c2, c3 = st.columns(3)
    with c1:
        active = "🔵 **ACTIVE**" if days_in <= PHASE_ENTRY_DAYS else ""
        st.markdown(f"**Days 1–14 (Entry)** {active}\n- Gate 2 daily\n- 20/50 MA on holdings\n- Ignore Gate 1")
    with c2:
        active = "🔵 **ACTIVE**" if PHASE_ENTRY_DAYS < days_in <= PHASE_ROTATION_DAYS else ""
        st.markdown(f"**Days 15–45 (Rotation)** {active}\n- Momentum RSI + Factor V\n- Mag7 50-day alignment\n- Rotate, don't exit")
    with c3:
        active = "🔵 **ACTIVE**" if days_in > PHASE_ROTATION_DAYS else ""
        st.markdown(f"**Days 46+ (Hold)** {active}\n- Gate 1 only\n- 20/50/200-day mechanical stop\n- Ignore Gate 2")

    return {"phase": phase, "days_in": days_in}


def render_gate5() -> dict:
    """Render Gate 5 exit triggers + sanity check."""
    st.subheader("Gate 5 — Exit Triggers")

    c1, c2 = st.columns(2)
    with c1:
        rule = EXIT_RULES["thesis_broken"]
        st.markdown(f"**EXIT 1: {rule['description']}**\n→ {rule['action']}")
    with c2:
        rule = EXIT_RULES["mechanical_stop"]
        st.markdown(f"**EXIT 2: {rule['description']}**\n→ {rule['action']}")

    partial = EXIT_RULES["partial_stop"]
    st.markdown(f"**PARTIAL: {partial['description']}**\n→ {partial['action']}")

    st.markdown("**Exit Sanity Check (NOT exits)**")
    cols = st.columns(4)
    checks: list[bool] = []
    for i, trigger in enumerate(NOT_EXIT_TRIGGERS):
        with cols[i % 4]:
            checks.append(st.checkbox(trigger, key=f"g5_not_{i}"))

    if any(checks):
        st.warning("⚠️ These are **NOT** exit triggers per the framework. Stay the course.")

    return {"sanity_checks": checks}


def render_log_button(gate1: dict, gate2: dict, gate3: dict, regime: str = "") -> bool:
    """Render the 'Log Today' button. Returns True if logged."""
    if st.button("📝 Log Today's Reading", key="log_btn"):
        cp = gate2.get("cp_scores", {}) if isinstance(gate2, dict) else {}
        log_reading(
            LOG_FILE,
            HEADERS,
            date=datetime.now().strftime("%Y-%m-%d"),
            baas=gate1.get("baas", ""),
            claims=gate1.get("claims", ""),
            sp_yoy=gate1.get("sp_yoy", ""),
            margins=gate1.get("margins", ""),
            cp5=cp.get("cp5", 0),
            cp6=cp.get("cp6", 0),
            cp7=cp.get("cp7", 0),
            cp8=cp.get("cp8", 0),
            cp9=cp.get("cp9", 0),
            cp10=cp.get("cp10", 0),
            confluence=CONFLUENCE_BONUS if gate2.get("confluence_bull") else 0,
            score=gate2.get("raw_score", 0),
            size=gate3.get("final_size", 0),
            regime=regime,
            notes="",
        )
        st.success("Logged to daily_log.csv")
        return True
    return False


def render_macro_gates(
    test_scenario: dict | None = None,
    bb_data: dict | None = None,
    spy_auto: float | None = None,
    margin_data: dict | None = None,
    log_df: pd.DataFrame | None = None,
    indicator_statuses: dict | None = None,
    scores: dict | None = None,
    dxy_auto: str | None = None,
    **kwargs,
) -> tuple[dict, dict]:
    """Wrapper to render Gate 0 and Gate 1 macro checks sequentially."""
    g0_res = render_gate0(test_scenario=test_scenario, dxy_auto=dxy_auto)
    g1_res = render_gate1(
        test_scenario=test_scenario,
        bb_data=bb_data,
        spy_auto=spy_auto,
        margin_data=margin_data,
        log_df=log_df,
    )
    return g0_res, g1_res