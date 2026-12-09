"""
etf_breadth_ui.py — Isolated Streamlit caching, Quick Refresh controls, and
interactive ETF breadth RSI visualizations.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from etf_breadth_loader import (
    DEFAULT_WINDOWS,
    calculate_etf_breadth_metrics,
    load_etf_definitions,
)

STATE_NONCE_KEY = "etf_breadth_refresh_nonce"
STATE_TIMESTAMP_KEY = "etf_breadth_last_refreshed"


def init_breadth_session_state() -> None:
    """Initialize refresh counter and timestamp in session_state."""
    if STATE_NONCE_KEY not in st.session_state:
        st.session_state[STATE_NONCE_KEY] = 0
    if STATE_TIMESTAMP_KEY not in st.session_state:
        st.session_state[STATE_TIMESTAMP_KEY] = None


def trigger_quick_refresh() -> None:
    """Increment refresh nonce and record timestamp without clearing unrelated caches."""
    init_breadth_session_state()
    st.session_state[STATE_NONCE_KEY] = int(st.session_state[STATE_NONCE_KEY]) + 1
    st.session_state[STATE_TIMESTAMP_KEY] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@st.cache_data(show_spinner=False)
def get_cached_etf_breadth(
    module_names: tuple[str, ...],
    windows: tuple[int, ...],
    period: str,
    refresh_nonce: int,
) -> dict[str, Any]:
    """Cache only ETF breadth RSI calculations, isolated from macro/parser pipelines."""
    defs = load_etf_definitions(module_names=list(module_names))
    return calculate_etf_breadth_metrics(
        etf_definitions=defs,
        windows=windows,
        period=period,
        refresh_nonce=refresh_nonce,
    )


def build_sorted_breadth_bar_chart(
    summary_df: pd.DataFrame,
    metric_col: str,
    title: str | None = None,
) -> go.Figure:
    """Render a sorted horizontal bar chart with 30, 50, and 70 RSI reference lines."""
    plot_df = summary_df.dropna(subset=[metric_col]).copy()
    plot_df = plot_df.sort_values(metric_col, ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df[metric_col],
            y=plot_df["ETF"],
            orientation="h",
            text=plot_df[metric_col].map(lambda v: f"{v:.2f}"),
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                f"{metric_col}: %{{x:.2f}}<br>"
                "% > 50 (14d): %{customdata[1]}%<extra></extra>"
            ),
            customdata=list(
                zip(
                    plot_df.get("Sector", pd.Series([""] * len(plot_df))),
                    plot_df.get("% > 50 (14d)", pd.Series([0.0] * len(plot_df))),
                )
            ),
        )
    )

    for level, dash_style, label_text in (
        (30, "dot", "Oversold (30)"),
        (50, "dash", "Neutral (50)"),
        (70, "dot", "Overbought (70)"),
    ):
        fig.add_vline(
            x=level,
            line_width=1.2,
            line_dash=dash_style,
            annotation_text=label_text,
            annotation_position="top",
        )

    fig.update_layout(
        title=title or f"ETF Breadth — {metric_col}",
        xaxis_title=metric_col,
        yaxis_title="ETF",
        xaxis=dict(range=[0, 100]),
        height=max(340, 38 * max(len(plot_df), 4) + 110),
        margin=dict(l=20, r=40, t=55, b=40),
    )
    return fig


def build_multi_horizon_line_chart(
    summary_df: pd.DataFrame,
    agg_prefix: str = "Weighted RSI",
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
) -> go.Figure:
    """Plot RSI across lookback horizons (14d, 20d, 50d, 200d) per ETF with 30/50/70 lines."""
    x_labels = [f"{w}d" for w in windows]
    fig = go.Figure()

    for _, row in summary_df.iterrows():
        y_vals = [row.get(f"{agg_prefix} {w}d") for w in windows]
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=y_vals,
                mode="lines+markers",
                name=str(row["ETF"]),
            )
        )

    for level, dash_style in ((30, "dot"), (50, "dash"), (70, "dot")):
        fig.add_hline(y=level, line_width=1.2, line_dash=dash_style)

    fig.update_layout(
        title=f"Multi-Horizon {agg_prefix} by ETF",
        xaxis_title="Lookback Window",
        yaxis_title="RSI",
        yaxis=dict(range=[0, 100]),
        height=400,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def render_etf_breadth_section(
    module_names: list[str] | tuple[str, ...] | None = None,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    period: str = "2y",
) -> None:
    """Render Quick Refresh bar, status metadata, interactive charts, and tables."""
    init_breadth_session_state()

    defs = load_etf_definitions(module_names=module_names)
    active_modules = tuple(info["module"] for info in defs.values())

    top_left, top_mid, top_right = st.columns([2, 2, 1.5])
    with top_left:
        agg_choice = st.selectbox(
            "Aggregation Metric",
            options=["Weighted RSI", "Mean RSI", "Median RSI"],
            key="etf_breadth_agg_choice",
        )
    with top_mid:
        window_choice = st.selectbox(
            "Lookback Window",
            options=list(windows),
            format_func=lambda w: f"{w}d",
            key="etf_breadth_window_choice",
        )
    with top_right:
        st.write("")
        if st.button("Quick Refresh", key="etf_breadth_quick_refresh_btn", use_container_width=True):
            trigger_quick_refresh()

    last_refreshed = st.session_state.get(STATE_TIMESTAMP_KEY)
    nonce = int(st.session_state.get(STATE_NONCE_KEY, 0))
    st.caption(
        f"Loaded ETFs: **{len(active_modules)}** | Refresh Nonce: `{nonce}` | "
        f"Last Refreshed: **{last_refreshed or 'Initial load'}**"
    )

    if not active_modules:
        st.warning("No ETF holding modules were found. Add ETF modules or check module imports.")
        return

    payload = get_cached_etf_breadth(
        module_names=active_modules,
        windows=tuple(windows),
        period=period,
        refresh_nonce=nonce,
    )

    missing_tickers = payload.get("missing_tickers", [])
    if missing_tickers:
        st.info(f"Missing or no price history returned for tickers: {', '.join(missing_tickers)}")

    summary_df: pd.DataFrame = payload.get("summary_df", pd.DataFrame())
    holdings_df: pd.DataFrame = payload.get("holdings_df", pd.DataFrame())

    metric_col = f"{agg_choice} {window_choice}d"
    if summary_df.empty or metric_col not in summary_df.columns or summary_df[metric_col].dropna().empty:
        st.warning(f"No valid RSI values available for {metric_col}.")
        return

    chart_tab, horizon_tab, table_tab = st.tabs(["Sorted Bar Chart", "Multi-Horizon View", "Constituent & Breadth Data"])

    with chart_tab:
        fig_bar = build_sorted_breadth_bar_chart(summary_df=summary_df, metric_col=metric_col)
        st.plotly_chart(fig_bar, use_container_width=True)

    with horizon_tab:
        fig_line = build_multi_horizon_line_chart(
            summary_df=summary_df,
            agg_prefix=agg_choice,
            windows=tuple(windows),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with table_tab:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        if not holdings_df.empty:
            selected_etf = st.selectbox(
                "Inspect Constituent Holdings",
                options=sorted(holdings_df["ETF"].unique()),
                key="etf_breadth_detail_etf",
            )
            st.dataframe(
                holdings_df[holdings_df["ETF"] == selected_etf],
                use_container_width=True,
                hide_index=True,
            )