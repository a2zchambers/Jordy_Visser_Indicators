#!/usr/bin/env python3
"""
ui/dashboard.py — Streamlit rendering for the ticker dashboard,
macro signals summary table, sector breakdown, portfolio metrics, and factor charts.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from Code_Modules.Logic.signals import (
    get_baa_signal,
    get_breadth_signal,
    get_dynamic_signal,
    get_factor_v_signal,
    get_lsta_signal,
    get_qmj_signal,
    get_vix6m_signal,
    relative_signal,
    ticker_alerts,
)
from Code_Modules.Utilis.helpers import (
    fmt_bps,
    fmt_mcap,
    fmt_num,
    fmt_pct,
    fmt_price,
    fmt_rsi,
    fmt_str,
    load_log,
    staleness_report,
)
from config import (
    BASE_DIR,
    HEADERS,
    LOG_FILE,
    STALE_BAA10Y_H,
    STALE_BLOOMBERG_H,
    STALE_BREADTH_H,
    STALE_EMPSIT_H,
    STALE_VIX6M_H,
)

try:
    from config import TICKER_THESIS
except ImportError:
    TICKER_THESIS = {}


def _to_float(val: object) -> float | None:
    """Safely convert a value to float, returning None for None/NaN/non-numeric."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if pd.isna(f) else f
    except (ValueError, TypeError):
        return None


def _rsi_status_icon(val: float | int | None, low: float = 30.0, high: float = 70.0) -> str:
    """Return a traffic-light status icon for an RSI value."""
    num = _to_float(val)
    if num is None:
        return "🟡"
    if num < low:
        return "🟢"
    if num > high:
        return "🔴"
    return "🟡"


def _breadth_status_icon(breadth_payload: dict | None) -> str:
    """Return status icon for a breadth RSI dictionary payload."""
    if not isinstance(breadth_payload, dict):
        return "🟡"
    num = _to_float(breadth_payload.get("breadth_rsi"))
    if num is None:
        return "🟡"
    if num < 25:
        return "🟢"
    if num > 85:
        return "🔴"
    return "🟡"


# ═══════════════════════════════════════════════════════════════
# PORTFOLIO SUMMARY & SECTOR BREAKDOWN
# ═══════════════════════════════════════════════════════════════

def render_portfolio_summary(
    scores: dict,
    signals: dict,
    full_df: pd.DataFrame | None,
    buy_list: list,
    avoid_list: list,
) -> None:
    """Render top-level metric cards for regime, sizing, and universe counts."""
    st.markdown("### 🏛️ Executive Summary & Deployment")

    col1, col2, col3, col4 = st.columns(4)

    regime = str(signals.get("regime", "risk_on")).upper()
    size_pct = scores.get("size", scores.get("size_pct", 100))
    raw_score = _to_float(scores.get("raw_score")) or 0.0

    above_200d = 0
    if (
        isinstance(full_df, pd.DataFrame)
        and not full_df.empty
        and "vs 200d %" in full_df.columns
        and buy_list
    ):
        buy_df = full_df[full_df["Ticker"].isin(buy_list)]
        if not buy_df.empty:
            vs_200d = pd.to_numeric(buy_df["vs 200d %"], errors="coerce").dropna()
            above_200d = int((vs_200d > 0).sum())

    col1.metric("Active Regime", regime, delta=f"Score: {raw_score:+.1f}")
    col2.metric("Target Sizing", f"{size_pct}%", delta="Gate 3 Adjusted")
    col3.metric("BUY Universe", f"{len(buy_list)} Tickers", delta=f"{above_200d} above 200d MA")
    col4.metric("AVOID Universe", f"{len(avoid_list)} Tickers", delta="Filtered Out")

    st.divider()


def render_sector_breakdown(full_df: pd.DataFrame | None) -> None:
    """Render a GICS Sector breakdown showing constituent distribution and performance."""
    if not isinstance(full_df, pd.DataFrame) or full_df.empty or "Sector" not in full_df.columns:
        return

    with st.expander("📈 Sector Breadth & Distribution Breakdown", expanded=False):
        agg_spec: dict[str, tuple[str, object]] = {"Total_Tickers": ("Ticker", "count")}
        if "Group" in full_df.columns:
            agg_spec["Buy_Count"] = ("Group", lambda s: int((s == "BUY").sum()))
        if "RSI 14d" in full_df.columns:
            agg_spec["Avg_RSI"] = ("RSI 14d", "mean")
        if "vs 200d %" in full_df.columns:
            agg_spec["Avg_Dist_200d"] = ("vs 200d %", "mean")

        sector_grp = full_df.groupby("Sector", dropna=False).agg(**agg_spec).reset_index()
        for numeric_col in ("Avg_RSI", "Avg_Dist_200d"):
            if numeric_col in sector_grp.columns:
                sector_grp[numeric_col] = pd.to_numeric(sector_grp[numeric_col], errors="coerce").round(1)

        st.dataframe(sector_grp, width="stretch", hide_index=True)


# ═══════════════════════════════════════════════════════════════
# TICKER DASHBOARD
# ═══════════════════════════════════════════════════════════════

def _enrich_ticker_df(
    full_df: pd.DataFrame,
    spy_rsi: float | None,
    breadth_data: dict | None,
    margin_data: dict | None,
) -> pd.DataFrame:
    """Compute thesis, relative RSI, dynamic signal, breadth, and margin columns."""
    df = full_df.copy()

    if "Ticker" in df.columns:
        df["Thesis"] = df["Ticker"].map(TICKER_THESIS).fillna("—")
    else:
        df["Thesis"] = "—"

    spy_val = _to_float(spy_rsi)
    if spy_val is not None and "RSI 14d" in df.columns:
        df["S&P RSI"] = spy_val
        df["vs S&P RSI"] = df["RSI 14d"].apply(
            lambda x: relative_signal(_to_float(x), spy_val) if _to_float(x) is not None else "—"
        )
    else:
        df["S&P RSI"] = None
        df["vs S&P RSI"] = "—"

    df["Signal"] = df.apply(get_dynamic_signal, axis=1)

    if isinstance(breadth_data, dict) and breadth_data:
        b_val = _to_float(breadth_data.get("breadth_rsi"))
        df["Breadth RSI (CP6)"] = b_val
        df["Breadth Signal"] = get_breadth_signal(b_val)
        df["Breadth Trend"] = breadth_data.get("trend_5d", "—")
    else:
        df["Breadth RSI (CP6)"] = None
        df["Breadth Signal"] = "—"
        df["Breadth Trend"] = "—"

    if isinstance(margin_data, dict) and margin_data:
        df["S&P Margin"] = margin_data.get("aggregate_margin_pct")
        df["Margin Signal"] = margin_data.get("signal", "—")
    else:
        df["S&P Margin"] = None
        df["Margin Signal"] = "—"

    return df


def _build_column_formatters(columns: list[str]) -> dict[str, object]:
    """Build a Styler format dictionary restricted to columns present in the DataFrame."""
    all_formatters: dict[str, object] = {
        "Price": fmt_price,
        "20d MA": fmt_price,
        "50d MA": fmt_price,
        "200d MA": fmt_price,
        "vs 200d %": fmt_pct,
        "RSI 14d": fmt_rsi,
        "RSI Wk": fmt_rsi,
        "RSI Mo": fmt_rsi,
        "S&P RSI": fmt_rsi,
        "vs S&P RSI": fmt_str,
        "5d Ret": fmt_pct,
        "7d Ret": fmt_pct,
        "1m Ret": fmt_pct,
        "3m Ret": fmt_pct,
        "52w High": fmt_price,
        "52w Low": fmt_price,
        "From High %": fmt_pct,
        "Mkt Cap": fmt_mcap,
        "Op Margin": lambda x: f"{float(x) * 100:.1f}%" if _to_float(x) is not None else "—",
        "S&P Margin": fmt_num,
        "Margin Signal": fmt_str,
        "Breadth RSI (CP6)": fmt_rsi,
        "Breadth Signal": fmt_str,
        "Breadth Trend": fmt_str,
        "BAA Spread": fmt_bps,
        "Thesis": fmt_str,
        "Signal": fmt_str,
    }
    return {col: fn for col, fn in all_formatters.items() if col in columns}


def render_ticker_dashboard(
    full_df: pd.DataFrame | None,
    spy_rsi: float | None = None,
    breadth_data: dict | None = None,
    margin_data: dict | None = None,
    bb_data: dict | None = None,
    buy_list: list | None = None,
    avoid_list: list | None = None,
    scores: dict | None = None,
    signals: dict | None = None,
) -> None:
    """Render the full ticker table with computed columns, view filters, and alerts."""
    if buy_list is None:
        buy_list = (
            full_df["Ticker"].tolist()
            if isinstance(full_df, pd.DataFrame) and not full_df.empty and "Ticker" in full_df.columns
            else []
        )
    if avoid_list is None:
        avoid_list = []

    if scores and signals:
        render_portfolio_summary(scores, signals, full_df, buy_list, avoid_list)

    st.markdown("### 📊 Ticker Dashboard")
    st.caption("Per-ticker data from Yahoo Finance. Macro signals from JSON files.")

    if not isinstance(full_df, pd.DataFrame) or full_df.empty:
        st.warning("⚠️ Ticker data unavailable — Yahoo Finance may be rate-limiting. Try again in a few minutes.")
        return

    enriched_df = _enrich_ticker_df(full_df, spy_rsi, breadth_data, margin_data)

    view_filter = st.radio(
        "Filter Tickers:",
        ["All Universe", "BUY List Only", "AVOID List Only", "Triggered Alerts Only"],
        horizontal=True,
        key="dashboard_view_filter",
    )

    display_df = enriched_df
    if "Ticker" in display_df.columns:
        if view_filter == "BUY List Only":
            display_df = display_df[display_df["Ticker"].isin(buy_list)]
        elif view_filter == "AVOID List Only":
            display_df = display_df[display_df["Ticker"].isin(avoid_list)]
    if view_filter == "Triggered Alerts Only" and "Signal" in display_df.columns:
        display_df = display_df[display_df["Signal"] != "—"]

    render_sector_breakdown(enriched_df)

    formatters = _build_column_formatters(display_df.columns.tolist())
    styled_table = display_df.style.format(formatters) if formatters else display_df
    st.dataframe(styled_table, width="stretch", hide_index=True)

    alerts = ticker_alerts(enriched_df, buy_list)
    severity_map = {
        "error": st.error,
        "warning": st.warning,
        "success": st.success,
    }
    for alert in alerts:
        renderer = severity_map.get(alert.get("severity", ""), st.info)
        tickers_str = ", ".join(alert.get("tickers", []))
        renderer(f"**{alert.get('message', 'Alert')}:** {tickers_str}")


# ═══════════════════════════════════════════════════════════════
# MACRO SIGNALS SUMMARY, LOG PREVIEW & STALENESS
# ═══════════════════════════════════════════════════════════════

def _build_macro_rows(
    gate1: dict,
    breadth_data: dict | None,
    breadth_14d_data: dict | None,
    breadth_20d_data: dict | None,
    breadth_50d_data: dict | None,
    margin_data: dict | None,
    vix_val: float | None,
    dxy: str,
    spy_rsi: float | None,
    baa10y_data: dict | None,
    vix6m_data: dict | None,
    lsta_ts_data: dict | None,
    qmj_data: dict | None,
    spy_rsi_by_horizon: dict[str, float | None] | None = None,
) -> list[dict]:
    """Assemble CP1–CP10 and reference market rows for the macro signals table."""
    baas = _to_float(gate1.get("baas")) or 0.0
    claims = gate1.get("claims", "—")
    sp_yoy = gate1.get("sp_yoy", "—")
    margins = gate1.get("margins", "—")

    breadth_val = _to_float(breadth_data.get("breadth_rsi")) if isinstance(breadth_data, dict) else None
    breadth_sig = get_breadth_signal(breadth_val) if breadth_val is not None else "—"

    margin_val = margin_data.get("aggregate_margin_pct") if isinstance(margin_data, dict) else None
    margin_sig = margin_data.get("signal", "—") if isinstance(margin_data, dict) else "—"

    vix6m_val = (
        _to_float(vix6m_data.get("summary", {}).get("latest_close"))
        if isinstance(vix6m_data, dict)
        else None
    )
    vix6m_sig = get_vix6m_signal(vix6m_val)

    lsta_trend = "—"
    if isinstance(lsta_ts_data, dict) and lsta_ts_data:
        from config import _lsta_trend
        lsta_trend = _lsta_trend(lsta_ts_data)
    lsta_sig = get_lsta_signal(lsta_trend)

    qmj_sig_raw = qmj_data.get("latest_signal", "—") if isinstance(qmj_data, dict) else "—"
    qmj_sig = get_qmj_signal(qmj_sig_raw)

    fv_trend = qmj_data.get("factor_v_trend", "—") if isinstance(qmj_data, dict) else "—"
    fv_sig = get_factor_v_signal(fv_trend)

    spot_vix = _to_float(vix_val)

    rows = [
        {
            "CP": "CP1",
            "Signal": "BAA Spread",
            "Value": f"{baas:.0f} bps" if baas else "—",
            "Status": "🔴" if baas > 600 else "🟢",
            "Detail": get_baa_signal(baas),
            "Source": "FRED (auto)" if baa10y_data else "Bloomberg / Manual",
        },
        {
            "CP": "CP2",
            "Signal": "Jobless Claims",
            "Value": claims,
            "Status": "🔴" if "Rising" in str(claims) else "🟢",
            "Detail": "3+ weeks rising = recession risk",
            "Source": "BLS / Manual",
        },
        {
            "CP": "CP3",
            "Signal": "S&P 500 YoY",
            "Value": sp_yoy,
            "Status": "🔴" if sp_yoy == "Negative" else "🟢",
            "Detail": "Negative = bear market",
            "Source": "Yahoo (auto)",
        },
        {
            "CP": "CP4",
            "Signal": "S&P Margins",
            "Value": f"{margin_val}% ({margin_sig})" if margin_val is not None else margins,
            "Status": "🔴" if "Declining" in str(margins) else "🟢",
            "Detail": "Declining 3+ mo = earnings compression",
            "Source": "EDGAR (auto)",
        },
        {
            "CP": "CP5",
            "Signal": "QMJ Inverted",
            "Value": qmj_sig_raw,
            "Status": "🔴" if qmj_sig_raw == "inverted" else "🟢",
            "Detail": qmj_sig,
            "Source": "AQR Excel (auto)",
        },
        {
            "CP": "CP6",
            "Signal": "Breadth RSI",
            "Value": f"{breadth_val}" if breadth_val is not None else "—",
            "Status": _breadth_status_icon(breadth_data),
            "Detail": breadth_sig,
            "Source": "Yahoo (auto)",
        },
    ]

    for horizon, payload in (
        ("14d", breadth_14d_data),
        ("20d", breadth_20d_data),
        ("50d", breadth_50d_data),
    ):
        h_val = _to_float(payload.get("breadth_rsi")) if isinstance(payload, dict) else None
        rows.append({
            "CP": f"CP6-{horizon}",
            "Signal": f"Breadth RSI ({horizon})",
            "Value": f"{h_val}" if h_val is not None else "—",
            "Status": _breadth_status_icon(payload),
            "Detail": get_breadth_signal(h_val) if h_val is not None else "—",
            "Source": "Parsed JSON (auto)",
        })

    rows.extend([
        {
            "CP": "CP7",
            "Signal": "Factor V",
            "Value": fv_trend,
            "Status": (
                "🟢" if fv_trend == "falling_from_highs"
                else "🔴" if fv_trend == "rising_from_lows"
                else "🟡"
            ),
            "Detail": fv_sig,
            "Source": "AQR Excel (auto)",
        },
        {
            "CP": "CP8",
            "Signal": "Leveraged Loan (LSTA)",
            "Value": lsta_trend,
            "Status": (
                "🟢" if lsta_trend == "rising"
                else "🔴" if lsta_trend == "falling"
                else "🟡"
            ),
            "Detail": lsta_sig,
            "Source": "Morningstar (auto)",
        },
        {
            "CP": "CP9",
            "Signal": "VIX6M",
            "Value": f"{vix6m_val:.1f}" if vix6m_val is not None else "—",
            "Status": (
                "🔴" if (vix6m_val is not None and vix6m_val > 30)
                else "🟢" if (vix6m_val is not None and vix6m_val < 20)
                else "🟡"
            ),
            "Detail": vix6m_sig,
            "Source": "CBOE (auto)",
        },
        {
            "CP": "CP10",
            "Signal": "Momentum RSI (W+M)",
            "Value": "See ticker table",
            "Status": "🟡",
            "Detail": "Both >70 = extreme (per-ticker)",
            "Source": "Yahoo (auto)",
        },
        {
            "CP": "—",
            "Signal": "VIX (spot)",
            "Value": f"{spot_vix:.1f}" if spot_vix is not None else "—",
            "Status": "🟡" if (spot_vix is not None and spot_vix > 25) else "🟢",
            "Detail": "Elevated if > 25",
            "Source": "Yahoo (auto)",
        },
        {
            "CP": "—",
            "Signal": "DXY 20d MA",
            "Value": dxy,
            "Status": "🟢" if "Falling" in str(dxy) else "🟡",
            "Detail": "Falling = global risk-on",
            "Source": "Yahoo (auto)",
        },
    ])

    fallback_spy = _to_float(spy_rsi)
    horizon_map = spy_rsi_by_horizon if isinstance(spy_rsi_by_horizon, dict) else {}

    for horizon, label in (
        ("14d", "SPY RSI (14d)"),
        ("20d", "SPY RSI (20d)"),
        ("50d", "SPY RSI (50d)"),
        ("200d", "SPY RSI (200d)"),
    ):
        if horizon in horizon_map:
            h_rsi = _to_float(horizon_map.get(horizon))
        elif horizon == "14d":
            h_rsi = fallback_spy
        else:
            h_rsi = None

        rows.append({
            "CP": "—",
            "Signal": label,
            "Value": f"{h_rsi:.1f}" if h_rsi is not None else "—",
            "Status": _rsi_status_icon(h_rsi),
            "Detail": "Reference for relative strength",
            "Source": "Parsed JSON (auto)",
        })

    return rows


def render_macro_signals(
    gate1: dict,
    gate2: dict,
    breadth_data: dict | None = None,
    breadth_14d_data: dict | None = None,
    breadth_20d_data: dict | None = None,
    breadth_50d_data: dict | None = None,
    margin_data: dict | None = None,
    bb_data: dict | None = None,
    vix_val: float | None = None,
    dxy: str = "—",
    spy_rsi: float | None = None,
    baa10y_data: dict | None = None,
    vix6m_data: dict | None = None,
    lsta_ts_data: dict | None = None,
    qmj_data: dict | None = None,
    spy_rsi_by_horizon: dict[str, float | None] | None = None,
) -> None:
    """Render the macro signals summary table, recent log preview, and staleness warnings."""
    st.markdown("### 📡 Macro Signals (All 10 Indicators)")
    st.caption("CP1–CP10 with current values, status, and source.")

    rows = _build_macro_rows(
        gate1=gate1 or {},
        breadth_data=breadth_data,
        breadth_14d_data=breadth_14d_data,
        breadth_20d_data=breadth_20d_data,
        breadth_50d_data=breadth_50d_data,
        margin_data=margin_data,
        vix_val=vix_val,
        dxy=dxy,
        spy_rsi=spy_rsi,
        baa10y_data=baa10y_data,
        vix6m_data=vix6m_data,
        lsta_ts_data=lsta_ts_data,
        qmj_data=qmj_data,
        spy_rsi_by_horizon=spy_rsi_by_horizon,
    )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("### ⏱️ Recent Historical Log Preview (`daily_log.csv`)")
    log_df = load_log(HEADERS, LOG_FILE)
    if isinstance(log_df, pd.DataFrame) and not log_df.empty:
        st.dataframe(log_df.tail(5), width="stretch", hide_index=True)
    else:
        st.info("No historical logs recorded yet. Use the **Log Today's Reading** button in Gate controls to start logging.")

    files_to_check = {
        "baa10y_data.json": STALE_BAA10Y_H,
        "vix6m_data.json": STALE_VIX6M_H,
        "breadth_rsi.json": STALE_BREADTH_H,
        "bloomberg_data.json": STALE_BLOOMBERG_H,
        "empsit_data.json": STALE_EMPSIT_H,
    }
    stale_files = [r for r in staleness_report(files_to_check, BASE_DIR) if r.get("stale")]
    if stale_files:
        names = ", ".join(f"{r['file']} ({r['age_hours']}h old)" for r in stale_files)
        st.warning(f"⚠️ Stale data: {names}. Re-run parsers.")


# ═══════════════════════════════════════════════════════════════
# FACTOR V & DRAWDOWN CHARTS
# ═══════════════════════════════════════════════════════════════

def render_factor_v_chart(qmj_data: dict | None) -> None:
    """Render Factor V composite trend and its sub-factors if available."""
    if not isinstance(qmj_data, dict):
        return

    raw_hist = qmj_data.get("factor_v_history")
    if not raw_hist and isinstance(qmj_data.get("factor_v"), dict):
        raw_hist = qmj_data["factor_v"].get("history")
    if not raw_hist:
        return

    with st.expander("📈 Factor V Composite & Sub-Factors (CP7)"):
        fv_hist = pd.DataFrame(raw_hist)
        if fv_hist.empty or "date" not in fv_hist.columns:
            st.info("No historical Factor V time series found in qmj_data.json.")
            return

        fv_hist["date"] = pd.to_datetime(fv_hist["date"])
        fv_hist = fv_hist.sort_values("date")

        fig = go.Figure()
        if "factor_v" in fv_hist.columns:
            fig.add_trace(
                go.Scatter(
                    x=fv_hist["date"],
                    y=fv_hist["factor_v"],
                    mode="lines",
                    name="Factor V (Composite)",
                    line=dict(width=2.5, color="#673ab7"),
                )
            )

        sub_factors = [
            ("momentum", "Momentum", "#00897b"),
            ("value", "Value", "#e53935"),
            ("quality", "Quality", "#1e88e5"),
            ("bab", "BAB", "#fb8c00"),
        ]
        for col, label, color in sub_factors:
            if col in fv_hist.columns:
                fig.add_trace(
                    go.Scatter(
                        x=fv_hist["date"],
                        y=fv_hist[col],
                        mode="lines",
                        name=label,
                        line=dict(width=1, dash="dot", color=color),
                        visible="legendonly",
                    )
                )

        fig.update_layout(
            height=300,
            yaxis_title="Factor Index Level",
            margin=dict(l=40, r=20, t=20, b=30),
            legend=dict(orientation="h", y=1.02, x=0),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Factor V composite tracking. Falling from highs = growth/momentum leading (risk-on).")


def render_drawdown_bar_chart(full_df: pd.DataFrame | None) -> None:
    """Render a bar chart of distance from 52-week highs across active tickers."""
    if not isinstance(full_df, pd.DataFrame) or full_df.empty or "From High %" not in full_df.columns:
        return

    with st.expander("📉 Ticker Drawdown Distribution (From 52w High)"):
        cols = ["Ticker", "From High %"] + (["Group"] if "Group" in full_df.columns else [])
        dd_df = full_df[cols].dropna(subset=["From High %"]).sort_values("From High %")
        if dd_df.empty:
            st.info("No 52-week drawdown data available.")
            return

        colors = (
            ["#2e7d32" if g == "BUY" else "#c62828" for g in dd_df["Group"]]
            if "Group" in dd_df.columns
            else "#1e88e5"
        )

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=dd_df["Ticker"],
                y=dd_df["From High %"],
                marker_color=colors,
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
            )
        )

        fig.update_layout(
            height=350,
            yaxis_title="Distance from 52w High (%)",
            xaxis_title="Ticker",
            margin=dict(l=40, r=20, t=20, b=40),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Green = BUY list constituents, Red = AVOID list constituents.")