#!/usr/bin/env python3
"""
Code_Modules/UI/ticker_rsi_ui.py

Step 4 Streamlit UI components for the S&P 500 Multi-Timeframe Ticker RSI
& Signal Engine:
  - Signal_Quality filter (hiding "Superficial / Noise" by default)
  - Constituent table with Signal_Summary, Signal_Action, Intercept_Why,
    Days_In_Current_Regime, and st.column_config hover tooltips
  - Watchlist CSV/JSON export of filtered views
  - Per-ticker Signal Inspector card
  - Sector multi-timeframe heatmap & cross-sectional diffusion metrics
  - Collapsible "What These Signals Mean & Noise Filter Guide" expander
"""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import streamlit as st

from Code_Modules.Logic.rsi_signal_definitions import (
    COLUMN_TOOLTIPS,
    EXPLICIT_IGNORE_RULES,
    INTERCEPT_DEFINITIONS,
    INTERCEPT_LEVEL_RULES,
    SIGNAL_DEFINITIONS,
    SIGNAL_QUALITY_TIERS,
    VS_SPY_SPREAD_ZONES,
    WINDOW_DEFINITIONS,
    get_intercept_definition,
    get_signal_definition,
)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return None if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return None


def compute_diffusion_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-sectional breadth diffusion metrics across S&P 500 rows."""
    total = len(rows)
    if total == 0:
        return {
            "total_tickers": 0,
            "pct_50d_gt_200d": 0.0,
            "bullish_crosses_today": 0,
            "bearish_crosses_today": 0,
            "pct_pullback_in_uptrend": 0.0,
            "net_high_conviction": 0,
        }

    gt_50_200 = 0
    bull_cross = 0
    bear_cross = 0
    pullbacks = 0
    hc_bull = 0
    hc_bear = 0

    for r in rows:
        r14 = _to_float(r.get("RSI 14d"))
        r50 = _to_float(r.get("RSI 50d"))
        r200 = _to_float(r.get("RSI 200d"))
        spread_50_200 = _to_float(r.get("Spread_50_200"))
        if spread_50_200 is None and r50 is not None and r200 is not None:
            spread_50_200 = r50 - r200

        if r50 is not None and r200 is not None and r50 > r200:
            gt_50_200 += 1

        event = str(r.get("Intercept_Event") or "")
        if event == "50d_cross_above_200d":
            bull_cross += 1
        elif event == "50d_cross_below_200d":
            bear_cross += 1

        if (
            str(r.get("Signal_Tag") or "") == "Pullback in Uptrend"
            or (
                r14 is not None
                and r50 is not None
                and r200 is not None
                and r14 < 35.0
                and r50 > 50.0
                and r200 > 50.0
            )
        ):
            pullbacks += 1

        if str(r.get("Signal_Quality") or "") == "High Conviction" and spread_50_200 is not None:
            if spread_50_200 > 0:
                hc_bull += 1
            elif spread_50_200 < 0:
                hc_bear += 1

    return {
        "total_tickers": total,
        "pct_50d_gt_200d": round((gt_50_200 / total) * 100.0, 1),
        "bullish_crosses_today": bull_cross,
        "bearish_crosses_today": bear_cross,
        "pct_pullback_in_uptrend": round((pullbacks / total) * 100.0, 1),
        "net_high_conviction": hc_bull - hc_bear,
    }


def build_sector_heatmap_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate average 14d/20d/50d/200d RSI, avg vs SPY, and % 50d > 200d by sector."""
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if "Sector" not in df.columns:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for sector, grp in df.groupby("Sector", dropna=False):
        sec_name = str(sector or "Unknown")
        s50 = pd.to_numeric(grp.get("RSI 50d"), errors="coerce")
        s200 = pd.to_numeric(grp.get("RSI 200d"), errors="coerce")
        both_valid = (s50.notna() & s200.notna()).sum()
        pct_above = (
            round(float(((s50 > s200) & s50.notna() & s200.notna()).sum() / both_valid) * 100.0, 1)
            if both_valid > 0
            else 0.0
        )

        records.append({
            "Sector": sec_name,
            "Tickers": int(len(grp)),
            "Avg RSI 14d": round(float(pd.to_numeric(grp.get("RSI 14d"), errors="coerce").mean()), 1),
            "Avg RSI 20d": round(float(pd.to_numeric(grp.get("RSI 20d"), errors="coerce").mean()), 1),
            "Avg RSI 50d": round(float(s50.mean()), 1),
            "Avg RSI 200d": round(float(s200.mean()), 1),
            "Avg vs SPY 14d": round(float(pd.to_numeric(grp.get("vs SPY"), errors="coerce").mean()), 1),
            "% 50d > 200d": pct_above,
        })

    return pd.DataFrame(records).sort_values("Avg RSI 50d", ascending=False).reset_index(drop=True)


def render_diffusion_strip(rows: list[dict[str, Any]]) -> None:
    """Render headline cross-sectional breadth diffusion metrics."""
    m = compute_diffusion_metrics(rows)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("% 50d > 200d RSI", f"{m['pct_50d_gt_200d']:.1f}%")
    c2.metric(
        "50d/200d Crosses Today",
        f"+{m['bullish_crosses_today']} / -{m['bearish_crosses_today']}",
    )
    c3.metric("% Pullback in Uptrend", f"{m['pct_pullback_in_uptrend']:.1f}%")
    c4.metric("Net High-Conviction", f"{m['net_high_conviction']:+d}")


def render_signal_guide_expander() -> None:
    """Render the collapsible 'What These Signals Mean & Noise Filter Guide' expander."""
    with st.expander("📖 What These Signals Mean & Noise Filter Guide", expanded=False):
        tab1, tab2, tab3, tab4 = st.tabs([
            "14d / 20d / 50d / 200d & vs SPY",
            "50d vs. 200d Crossovers & Levels",
            "Composite Multi-Timeframe States",
            "Superficial Traps & What to Ignore",
        ])

        with tab1:
            for horizon, info in WINDOW_DEFINITIONS.items():
                st.markdown(f"**{info['label']}** (`{info['approx_horizon']}`): {info['meaning']}")
            st.markdown("---")
            st.markdown("**vs SPY Relative Spread Zones (`Ticker RSI - SPY RSI`)**")
            for zone in VS_SPY_SPREAD_ZONES.values():
                st.markdown(f"* **{zone['label']}**: {zone['meaning']} *Action:* {zone['tactical_use']}")

        with tab2:
            for key, item in INTERCEPT_DEFINITIONS.items():
                if key == "None":
                    continue
                st.markdown(f"**{item['title']}**")
                st.markdown(f"* *Meaning:* {item['plain_meaning']}")
                st.markdown(f"* *Why it happens:* {item['why_it_happens']}")
                st.markdown(f"* *Tactical use:* {item['tactical_use']}")
                st.markdown(f"* *When to ignore:* {item['when_to_ignore']}")
            st.markdown("---")
            st.markdown("**Intercept Level Rules**")
            for rule_text in INTERCEPT_LEVEL_RULES.values():
                st.markdown(f"* {rule_text}")

        with tab3:
            for tag, sdef in SIGNAL_DEFINITIONS.items():
                st.markdown(f"### {sdef.title} (`{tag}`)")
                st.markdown(f"**Plain Meaning:** {sdef.plain_meaning}")
                st.markdown(f"**Why It Happens:** {sdef.why_it_happens}")
                st.markdown(f"**Tactical Use:** {sdef.tactical_use}")
                st.markdown(f"**When to Ignore:** {sdef.when_to_ignore}")

        with tab4:
            st.markdown("**Signal Quality Tiers**")
            for q_name, q_info in SIGNAL_QUALITY_TIERS.items():
                st.markdown(f"* **{q_info['title']}** (`{q_name}`): {q_info['rule']}")
            st.markdown("---")
            st.markdown("**Explicit Noise Suppression Rules**")
            for rule in EXPLICIT_IGNORE_RULES:
                st.markdown(f"* {rule}")


def render_ticker_signal_inspector(rows: list[dict[str, Any]]) -> None:
    """Render an interactive diagnostic inspector for a selected S&P 500 constituent."""
    if not rows:
        st.info("No constituent rows available to inspect.")
        return

    by_ticker = {str(r.get("Ticker")): r for r in rows if r.get("Ticker")}
    tickers = sorted(by_ticker.keys())
    if not tickers:
        return

    selected = st.selectbox("Inspect Ticker Signal", options=tickers, key="rsi_signal_inspector_ticker")
    row = by_ticker[selected]

    tag = str(row.get("Signal_Tag") or "Mixed / Transitional")
    sdef = get_signal_definition(tag)
    event = str(row.get("Intercept_Event") or "None")
    idef = get_intercept_definition(event)
    quality = str(row.get("Signal_Quality") or "Early / Watch")
    status = str(row.get("Data_Status") or "OK")
    ignored = str(row.get("Ignored_Reason") or "").strip()
    event_flag = str(row.get("Event_Flag") or "").strip()

    st.markdown(f"#### {selected} — {sdef.title}")
    st.caption(
        f"Sector: **{row.get('Sector', 'Unknown')}** | Quality: **{quality}** | "
        f"Data Status: **{status}** ({row.get('Bars_Available', 'N/A')} bars) | "
        f"Regime Streak: **{row.get('Days_In_Current_Regime', 0)}d**"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RSI 14d", f"{row.get('RSI 14d', 'N/A')}", f"vs SPY: {row.get('vs SPY', 'N/A')}")
    m2.metric("RSI 20d", f"{row.get('RSI 20d', 'N/A')}", f"vs SPY 20d: {row.get('vs SPY 20d', 'N/A')}")
    m3.metric("RSI 50d", f"{row.get('RSI 50d', 'N/A')}", f"vs SPY 50d: {row.get('vs SPY 50d', 'N/A')}")
    m4.metric("RSI 200d", f"{row.get('RSI 200d', 'N/A')}", f"vs SPY 200d: {row.get('vs SPY 200d', 'N/A')}")

    st.markdown(f"**Summary:** {row.get('Signal_Summary') or sdef.default_summary}")
    st.markdown(f"**Tactical Action:** {row.get('Signal_Action') or sdef.default_action}")
    st.markdown(
        f"**Intercept:** `{event}` at level `{row.get('Intercept_Level')}` — "
        f"{row.get('Intercept_Why') or idef['why_it_happens']}"
    )

    if ignored:
        st.warning(f"**Ignored / Noise Note:** {ignored}")
    if event_flag:
        st.info(f"**Event Flag:** {event_flag}")


def render_constituent_rsi_section(rows: list[dict[str, Any]]) -> None:
    """Render filters, table with tooltips, watchlist export, inspector, heatmap, and guide."""
    if not rows:
        st.warning("No S&P 500 RSI rows available.")
        return

    render_diffusion_strip(rows)
    render_signal_guide_expander()

    f1, f2, f3 = st.columns([2, 2, 1])
    available_qualities = ["High Conviction", "Early / Watch", "Superficial / Noise"]
    selected_qualities = f1.multiselect(
        "Signal Quality Filter",
        options=available_qualities,
        default=["High Conviction", "Early / Watch"],
        help="Superficial / Noise signals are hidden by default.",
    )

    sectors = sorted({str(r.get("Sector") or "Unknown") for r in rows})
    selected_sectors = f2.multiselect("GICS Sector", options=sectors, default=[])

    search_tkr = f3.text_input("Ticker Filter", value="").strip().upper()

    filtered: list[dict[str, Any]] = []
    for r in rows:
        q = str(r.get("Signal_Quality") or "Early / Watch")
        if selected_qualities and q not in selected_qualities:
            continue
        sec = str(r.get("Sector") or "Unknown")
        if selected_sectors and sec not in selected_sectors:
            continue
        if search_tkr and search_tkr not in str(r.get("Ticker") or "").upper():
            continue
        filtered.append(r)

    display_cols = [
        "Ticker",
        "Sector",
        "Close",
        "RSI 14d",
        "vs SPY",
        "RSI 20d",
        "vs SPY 20d",
        "RSI 50d",
        "vs SPY 50d",
        "RSI 200d",
        "vs SPY 200d",
        "Spread_50_200",
        "Days_In_Current_Regime",
        "Intercept_Event",
        "Intercept_Level",
        "Intercept_Why",
        "Signal_Tag",
        "Signal_Summary",
        "Signal_Action",
        "Signal_Quality",
        "Breadth_Alignment",
        "Ignored_Reason",
        "Data_Status",
    ]

    df_view = pd.DataFrame(filtered)
    present_cols = [c for c in display_cols if not df_view.empty and c in df_view.columns]
    col_config = {
        col: st.column_config.TextColumn(col, help=tip)
        for col, tip in COLUMN_TOOLTIPS.items()
        if col in present_cols
    }

    st.dataframe(
        df_view[present_cols] if present_cols else df_view,
        use_container_width=True,
        hide_index=True,
        column_config=col_config,
    )

    exp1, exp2 = st.columns(2)
    exp1.download_button(
        "Download Filtered Watchlist (CSV)",
        data=df_view[present_cols].to_csv(index=False) if present_cols else "",
        file_name="sp500_rsi_watchlist.csv",
        mime="text/csv",
    )
    exp2.download_button(
        "Download Filtered Watchlist (JSON)",
        data=json.dumps(filtered, indent=2),
        file_name="sp500_rsi_watchlist.json",
        mime="application/json",
    )

    st.markdown("---")
    render_ticker_signal_inspector(filtered if filtered else rows)

    with st.expander("Sector Multi-Timeframe Heatmap", expanded=False):
        hm_df = build_sector_heatmap_df(rows)
        if not hm_df.empty:
            st.dataframe(hm_df, use_container_width=True, hide_index=True)