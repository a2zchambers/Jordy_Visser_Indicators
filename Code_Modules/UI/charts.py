#!/usr/bin/env python3
"""
ui/charts.py — Streamlit rendering for all charts and sparklines.
Uses Plotly for interactive charts. No data fetching (receives DataFrames/dicts).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import AVOID_COLOR, BUY_COLOR, CHART_HEIGHT, SPY_MA_COLOR

try:
    from config import AVOID_LIST, BUY_LIST
except ImportError:
    BUY_LIST, AVOID_LIST = [], []

BREADTH_THRESHOLDS: list[tuple[float, str, str]] = [
    (25.0, "Buy", "green"),
    (40.0, "Scale", "lightgreen"),
    (75.0, "Trim", "orange"),
    (85.0, "Sell", "red"),
]

BREADTH_WINDOW_COLORS: dict[str, str] = {
    "14d": "#e53935",
    "20d": "#fb8c00",
    "50d": "#1e88e5",
    "200d": "#1a237e",
}


def _prepare_timeseries(
    records: list[dict] | pd.DataFrame | None,
    value_col: str,
    date_col: str = "date",
) -> pd.DataFrame:
    """Convert records into a date-sorted DataFrame with numeric values."""
    if records is None:
        return pd.DataFrame()
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    if df.empty or date_col not in df.columns or value_col not in df.columns:
        return pd.DataFrame()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col).reset_index(drop=True)
    return df


def _add_ma20_trace(
    fig: go.Figure,
    dates: pd.Series,
    series: pd.Series,
    color: str = "orange",
    line_dash: str = "dash",
) -> None:
    """Add a 20-period moving average trace when enough observations exist."""
    if len(series) >= 20:
        ma20 = series.rolling(20).mean()
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=ma20,
                mode="lines",
                name="20d MA",
                line=dict(width=1, dash=line_dash, color=color),
                hovertemplate="20d MA: %{y:.1f}<extra></extra>",
            )
        )


def _add_threshold_hlines(
    fig: go.Figure,
    thresholds: list[tuple[float, str, str]],
    include_labels: bool = True,
    line_dash: str = "dot",
    line_width: float = 1.0,
) -> None:
    """Add horizontal threshold lines to a Plotly figure."""
    for level, label, color in thresholds:
        kwargs: dict[str, object] = {
            "y": level,
            "line_dash": line_dash,
            "line_color": color,
            "line_width": line_width,
        }
        if include_labels:
            kwargs["annotation_text"] = label
            kwargs["annotation_font_size"] = 10
        fig.add_hline(**kwargs)


# ═══════════════════════════════════════════════════════════════
# PRICE HISTORY
# ═══════════════════════════════════════════════════════════════

def render_price_history(
    hist: pd.DataFrame | None,
    tickers: list[str],
    period: str = "6mo",
    spy_hist: pd.Series | None = None,
) -> None:
    """Render normalized price history chart with optional SPY 200d MA overlay."""
    st.markdown("### 📈 Price History")

    if not isinstance(hist, pd.DataFrame) or hist.empty:
        st.warning("No historical data returned.")
        return

    first_row = hist.iloc[0].replace(0, pd.NA)
    normalized = hist.div(first_row) * 100

    fig = go.Figure()
    buy_set = set(BUY_LIST)

    for ticker in tickers:
        if ticker not in normalized.columns:
            continue
        color = BUY_COLOR if ticker in buy_set else AVOID_COLOR
        fig.add_trace(
            go.Scatter(
                x=normalized.index,
                y=normalized[ticker],
                mode="lines",
                name=ticker,
                line=dict(width=1.5, color=color),
                hovertemplate=f"{ticker}: %{{y:.1f}}<extra></extra>",
            )
        )

    if isinstance(spy_hist, pd.Series) and len(spy_hist) >= 200:
        spy_ma200 = spy_hist.rolling(200).mean().dropna()
        if not spy_ma200.empty and spy_ma200.iloc[0] != 0:
            spy_ma200_norm = spy_ma200 / spy_ma200.iloc[0] * 100
            fig.add_trace(
                go.Scatter(
                    x=spy_ma200_norm.index,
                    y=spy_ma200_norm,
                    mode="lines",
                    name="SPY 200d MA",
                    line=dict(width=2, dash="dash", color=SPY_MA_COLOR),
                    hovertemplate="SPY 200d MA: %{y:.1f}<extra></extra>",
                )
            )

    fig.update_layout(
        height=CHART_HEIGHT,
        yaxis_title="Indexed (start = 100)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=40, b=30),
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")


def render_price_history_selector(
    fetch_history_fn,
    lookback_options: list[str] | None = None,
    default_tickers: list[str] | None = None,
) -> None:
    """Render range & ticker selector controls and display the normalized price chart."""
    if lookback_options is None:
        lookback_options = ["3mo", "6mo", "1y", "2y"]

    b_list = list(BUY_LIST)
    a_list = list(AVOID_LIST)
    universe_tickers = b_list + [t for t in a_list if t not in b_list]

    if default_tickers is None:
        default_tickers = b_list[:5] if b_list else universe_tickers[:5]

    c1, c2 = st.columns([1, 3])
    with c1:
        default_idx = lookback_options.index("6mo") if "6mo" in lookback_options else 0
        lookback = st.radio(
            "Range:",
            lookback_options,
            index=default_idx,
            horizontal=True,
            key="chart_range",
        )
    with c2:
        chart_tickers = st.multiselect(
            "Show:",
            universe_tickers,
            default=default_tickers,
            key="chart_tickers",
        )

    if not chart_tickers:
        return

    with st.spinner("Loading price history..."):
        hist = fetch_history_fn(chart_tickers, period=lookback)

    spy_hist = None
    try:
        spy_df = fetch_history_fn(["SPY"], period="2y")
        if isinstance(spy_df, pd.DataFrame) and not spy_df.empty and "SPY" in spy_df.columns:
            spy_hist = spy_df["SPY"]
    except Exception:
        pass

    render_price_history(hist, chart_tickers, lookback, spy_hist)


# ═══════════════════════════════════════════════════════════════
# BREADTH RSI CHARTS
# ═══════════════════════════════════════════════════════════════

def render_breadth_sparkline(breadth_data: dict | None) -> None:
    """Render the 6-month breadth RSI line chart with threshold bands."""
    if not isinstance(breadth_data, dict) or not breadth_data.get("history"):
        return

    bh = _prepare_timeseries(breadth_data["history"], "rsi")
    if bh.empty:
        return

    with st.expander("📈 Breadth RSI 6-Month Chart"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=bh["date"],
                y=bh["rsi"],
                mode="lines",
                name="Breadth RSI",
                line=dict(width=2, color="#1a237e"),
                hovertemplate="%{x|%b %d}<br>RSI: %{y:.1f}<extra></extra>",
            )
        )

        fig.add_hrect(
            y0=0, y1=25, fillcolor="green", opacity=0.1, line_width=0,
            annotation_text="STRONG BUY", annotation_position="bottom left",
        )
        fig.add_hrect(y0=25, y1=40, fillcolor="lightgreen", opacity=0.05, line_width=0)
        fig.add_hrect(
            y0=75, y1=85, fillcolor="orange", opacity=0.1, line_width=0,
            annotation_text="REDUCE", annotation_position="top left",
        )
        fig.add_hrect(
            y0=85, y1=100, fillcolor="red", opacity=0.1, line_width=0,
            annotation_text="SELL", annotation_position="top left",
        )

        _add_threshold_hlines(fig, BREADTH_THRESHOLDS, include_labels=True)

        fig.update_layout(
            height=300,
            yaxis=dict(range=[0, 100], title="RSI"),
            margin=dict(l=40, r=20, t=20, b=30),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        latest = breadth_data.get("breadth_rsi", "?")
        last_below = breadth_data.get("last_below_25", "N/A in 6mo")
        days_since = breadth_data.get("days_since_below_25", "—")
        st.caption(f"Current: **{latest}** | Last <25: {last_below} | Days since: {days_since}")


def render_breadth_windows_chart(breadth_windows: dict[str, dict | None]) -> None:
    """Render 14d, 20d, 50d, and 200d Breadth RSI series together with threshold lines."""
    valid = {
        k: v
        for k, v in (breadth_windows or {}).items()
        if isinstance(v, dict) and v.get("history")
    }
    if not valid:
        return

    with st.expander(
        "📈 Breadth RSI Multi-Timeframe Comparison (14d / 20d / 50d / 200d)",
        expanded=True,
    ):
        fig = go.Figure()
        has_series = False

        for label, payload in valid.items():
            bh = _prepare_timeseries(payload["history"], "rsi")
            if bh.empty:
                continue
            has_series = True
            fig.add_trace(
                go.Scatter(
                    x=bh["date"],
                    y=bh["rsi"],
                    mode="lines",
                    name=f"{label} (Latest: {payload.get('breadth_rsi', '—')})",
                    line=dict(width=2, color=BREADTH_WINDOW_COLORS.get(label)),
                    hovertemplate=f"{label} — %{{x|%b %d}}: %{{y:.1f}}<extra></extra>",
                )
            )

        if not has_series:
            st.info("No valid Breadth RSI history rows to plot.")
            return

        _add_threshold_hlines(fig, BREADTH_THRESHOLDS, include_labels=False)

        fig.update_layout(
            height=320,
            yaxis=dict(range=[0, 100], title="Breadth RSI"),
            margin=dict(l=40, r=20, t=20, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")


# ═══════════════════════════════════════════════════════════════
# S&P 500 MARGIN TREND
# ═══════════════════════════════════════════════════════════════

def render_margin_trend(margin_data: dict | None) -> None:
    """Render the 4-quarter margin trend."""
    if not isinstance(margin_data, dict) or not margin_data.get("trend_pct"):
        return

    trend = margin_data.get("trend_pct", [])
    quarters = margin_data.get("quarters") or [f"Q{i + 1}" for i in range(len(trend))]

    with st.expander("📈 S&P 500 Margin Trend (4 Qtrs)"):
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=quarters,
                y=trend,
                marker_color=["#2e7d32" if v >= 0 else "#c62828" for v in trend],
                text=[f"{v:.1f}%" for v in trend],
                textposition="outside",
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
            )
        )

        fig.update_layout(
            height=250,
            yaxis_title="Aggregate Margin %",
            margin=dict(l=40, r=20, t=20, b=30),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        yoy = margin_data.get("yoy_change_pct", 0)
        signal = margin_data.get("signal", "—")
        companies = margin_data.get("companies_included", 0)
        next_update = margin_data.get("next_update", "N/A")
        ttm_ni = margin_data.get("aggregate_ttm_ni_trillions", 0)
        ttm_rev = margin_data.get("aggregate_ttm_rev_trillions", 0)

        st.markdown(
            f"**Δ YoY:** {yoy:+.1f}pp | **Signal:** {signal} | "
            f"**Companies:** {companies} | **Next update:** {next_update}"
        )
        st.markdown(
            f"**TTM Net Income:** ${ttm_ni:.2f}T | **TTM Revenue:** ${ttm_rev:.2f}T"
        )

        if margin_data.get("stretched"):
            st.warning("⚠️ STRETCHED — margin above 20%. Watch for mean reversion.")


# ═══════════════════════════════════════════════════════════════
# MACRO SERIES CHARTS (LSTA, VIX6M, BAA10Y)
# ═══════════════════════════════════════════════════════════════

def render_lsta_chart(lsta_ts_data: dict | None) -> None:
    """Render the LSTA timeseries line chart (6 months)."""
    if not isinstance(lsta_ts_data, dict) or not lsta_ts_data.get("observations"):
        return

    obs = _prepare_timeseries(lsta_ts_data["observations"], "value")
    if obs.empty:
        return

    with st.expander("📈 LSTA Leveraged Loan Index (6-Month)"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=obs["date"],
                y=obs["value"],
                mode="lines",
                name="LSTA TR",
                line=dict(width=2, color="#1a237e"),
                fill="tozeroy",
                fillcolor="rgba(26,35,126,0.05)",
                hovertemplate="%{x|%b %d}<br>Level: %{y:.1f}<extra></extra>",
            )
        )
        _add_ma20_trace(fig, obs["date"], obs["value"], color="orange", line_dash="dash")

        latest = float(obs["value"].iloc[-1])
        first = float(obs["value"].iloc[0])
        change_pct = ((latest / first) - 1) * 100 if first else 0.0

        fig.update_layout(
            height=300,
            yaxis_title="Index Level",
            margin=dict(l=40, r=20, t=20, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch")

        trend = "Rising" if change_pct > 0 else "Falling"
        st.caption(
            f"Latest: **{latest:.2f}** | 6-mo change: **{change_pct:+.1f}%** ({trend}) | "
            f"Range: {obs['value'].min():.1f} – {obs['value'].max():.1f}"
        )


def render_vix6m_chart(vix6m_data: dict | None) -> None:
    """Render the VIX6M line chart with threshold bands."""
    if not isinstance(vix6m_data, dict) or not vix6m_data.get("observations"):
        return

    obs = _prepare_timeseries(vix6m_data["observations"], "close")
    if obs.empty:
        return

    with st.expander("📈 VIX6M (6-Month)"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=obs["date"],
                y=obs["close"],
                mode="lines",
                name="VIX6M",
                line=dict(width=2, color="#e65100"),
                hovertemplate="%{x|%b %d}<br>VIX6M: %{y:.1f}<extra></extra>",
            )
        )

        fig.add_hrect(
            y0=0, y1=20, fillcolor="green", opacity=0.08, line_width=0,
            annotation_text="Complacent", annotation_position="bottom left",
        )
        fig.add_hrect(y0=20, y1=30, fillcolor="yellow", opacity=0.05, line_width=0)
        fig.add_hrect(
            y0=30, y1=50, fillcolor="red", opacity=0.08, line_width=0,
            annotation_text="Stress", annotation_position="top left",
        )

        _add_threshold_hlines(
            fig,
            [(20.0, "20", "green"), (25.0, "25", "orange"), (30.0, "30", "red")],
            include_labels=True,
        )
        _add_ma20_trace(fig, obs["date"], obs["close"], color="gray", line_dash="dash")

        s = vix6m_data.get("summary") or {}
        fig.update_layout(
            height=300,
            yaxis_title="VIX6M",
            margin=dict(l=40, r=20, t=20, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch")

        st.caption(
            f"Latest: **{s.get('latest_close', '?')}** | "
            f"Range: {s.get('min_close', '?')} – {s.get('max_close', '?')} | "
            f"Median: {s.get('median_close', '?')} | "
            f"Up/Down: {s.get('up_days', '?')}/{s.get('down_days', '?')}"
        )


def render_baa10y_chart(baa10y_data: dict | None) -> None:
    """Render the BAA10Y credit spread line chart with threshold line."""
    if not isinstance(baa10y_data, dict) or not baa10y_data.get("observations"):
        return

    obs = _prepare_timeseries(baa10y_data["observations"], "value")
    if obs.empty:
        return

    if obs["value"].max() < 10:
        obs["value"] = obs["value"] * 100

    with st.expander("📈 BAA Credit Spread (6-Month)"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=obs["date"],
                y=obs["value"],
                mode="lines",
                name="BAA Spread",
                line=dict(width=2, color="#4a148c"),
                fill="tozeroy",
                fillcolor="rgba(74,20,140,0.05)",
                hovertemplate="%{x|%b %d}<br>Spread: %{y:.0f} bps<extra></extra>",
            )
        )

        _add_threshold_hlines(
            fig,
            [(600.0, "RED > 600 bps", "red"), (550.0, "WATCH > 550", "orange")],
            include_labels=True,
            line_dash="dash",
            line_width=1.25,
        )

        latest = float(obs["value"].iloc[-1])
        fig.update_layout(
            height=300,
            yaxis_title="Spread (bps)",
            margin=dict(l=40, r=20, t=20, b=30),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

        status = "🔴 RED" if latest > 600 else "🟠 WATCH" if latest > 550 else "🟢 GREEN"
        st.caption(
            f"Latest: **{latest:.0f} bps** ({status}) | "
            f"Range: {obs['value'].min():.0f} – {obs['value'].max():.0f} bps"
        )


# ═══════════════════════════════════════════════════════════════
# COMBINED CHARTS (SINGLE CALL FOR APP.PY)
# ═══════════════════════════════════════════════════════════════

def render_all_charts(
    fetch_history_fn,
    breadth_data: dict | None = None,
    margin_data: dict | None = None,
    lsta_ts_data: dict | None = None,
    vix6m_data: dict | None = None,
    baa10y_data: dict | None = None,
) -> None:
    """Render all charts in sequence. Call once from app.py."""
    st.divider()
    render_price_history_selector(fetch_history_fn)
    st.divider()
    render_breadth_sparkline(breadth_data)
    render_margin_trend(margin_data)
    render_lsta_chart(lsta_ts_data)
    render_vix6m_chart(vix6m_data)
    render_baa10y_chart(baa10y_data)