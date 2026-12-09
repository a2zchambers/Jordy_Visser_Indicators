"""
copper_gold_chart.py — Standalone Gate 0 Copper / Gold Ratio Timeseries & 20-Day SMA Module.

Setup & Run:
  1. Ensure packages are installed:
       pip install streamlit pandas plotly
  2. Place this file at `Code_Modules/Charts/copper_gold_chart.py`
     (or `Code_Modules/UI/charts/copper_gold_chart.py`).
  3. Generate or refresh `Parsed_Data/copper_gold_timeseries.json` via
     `copper_gold_timeseries.py` or the Refresh button in the UI.
  4. Test standalone with:
       streamlit run Code_Modules/Charts/copper_gold_chart.py
     Or import `render_gate0_copper_gold_timeseries` and `load_copper_gold_timeseries`.

Troubleshooting:
  - "No copper_gold_timeseries.json data loaded yet": verify `copper_gold_timeseries.json`
    exists in `Parsed_Data/`, `Source_Data/`, or the project root, or confirm
    `run_copper_gold_pipeline` is importable from `Code_Modules.Data.copper_gold_timeseries`.
  - Missing 20-day SMA line: ensure `timeseries` rows include numeric `sma_20` values.
  - Duplicate widget key error in Streamlit: pass a distinct `key_prefix` if rendering more
    than once on the same page.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _resolve_project_root() -> Path:
    """Resolve project root by walking up from this file until `config.py` or `Code_Modules` is found."""
    try:
        start = Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()
    for candidate in (start, *start.parents):
        if (candidate / "config.py").exists() or (candidate / "Code_Modules").is_dir():
            return candidate
    return start


ROOT_DIR = _resolve_project_root()
CODE_MODULES_DIR = ROOT_DIR / "Code_Modules"
for candidate_dir in (ROOT_DIR, CODE_MODULES_DIR):
    if candidate_dir.exists() and str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

try:
    from config import Parsed_Data, Source_Data
except ImportError:
    Parsed_Data = None
    Source_Data = None

try:
    from Code_Modules.Data.copper_gold_timeseries import run_copper_gold_pipeline
except ImportError:
    try:
        from copper_gold_timeseries import run_copper_gold_pipeline  # type: ignore[no-redef]
    except ImportError:
        run_copper_gold_pipeline = None  # type: ignore[assignment]


def _search_directories() -> list[Path]:
    """Return candidate directories for parsed JSONs, source files, and project root."""
    parsed_dir = (
        Path(Parsed_Data.DIR)
        if Parsed_Data is not None and getattr(Parsed_Data, "DIR", None)
        else ROOT_DIR / "Parsed_Data"
    )
    source_dir = (
        Path(Source_Data.DIR)
        if Source_Data is not None and getattr(Source_Data, "DIR", None)
        else ROOT_DIR / "Source_Data"
    )
    return [parsed_dir, source_dir, ROOT_DIR]


def load_copper_gold_timeseries(
    raw_data: dict | None = None,
) -> tuple[pd.DataFrame, dict, Path | None]:
    """
    Return `(cg_df, meta, resolved_path)` for the Copper/Gold ratio time series
    from `raw_data['copper_gold_timeseries']` or `copper_gold_timeseries.json`.
    """
    payload = raw_data.get("copper_gold_timeseries") if isinstance(raw_data, dict) else None
    resolved_path: Path | None = None

    for folder in _search_directories():
        candidate = folder / "copper_gold_timeseries.json"
        if candidate.exists():
            resolved_path = candidate
            if not isinstance(payload, dict) or not payload.get("timeseries"):
                try:
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                except Exception:
                    payload = {}
            break

    if not isinstance(payload, dict):
        return pd.DataFrame(), {}, resolved_path

    records = payload.get("timeseries") or []
    meta = {k: v for k, v in payload.items() if k != "timeseries"}
    if not records:
        return pd.DataFrame(), meta, resolved_path

    cg_df = pd.DataFrame(records)
    if "date" not in cg_df.columns:
        return pd.DataFrame(), meta, resolved_path

    cg_df["date"] = pd.to_datetime(cg_df["date"], errors="coerce")
    cg_df = cg_df.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    cg_df = cg_df.set_index("date").sort_index()
    cg_df.index.name = "Date"

    for col in ["copper", "gold", "raw_ratio", "ratio", "sma_20", "pct_vs_sma_20"]:
        if col in cg_df.columns:
            cg_df[col] = pd.to_numeric(cg_df[col], errors="coerce")

    return cg_df, meta, resolved_path


def build_copper_gold_figure(plot_df: pd.DataFrame) -> go.Figure:
    """Build the Plotly figure for Copper/Gold ratio vs. its 20-day moving average."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df.index,
            y=plot_df["ratio"],
            mode="lines",
            name="Copper / Gold (×1000)",
            hovertemplate="%{x|%Y-%m-%d}<br>Cu/Au Ratio: %{y:.4f}<extra></extra>",
        )
    )
    if "sma_20" in plot_df.columns and not plot_df["sma_20"].dropna().empty:
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["sma_20"],
                mode="lines",
                name="20-Day SMA",
                line=dict(dash="dash"),
                hovertemplate="%{x|%Y-%m-%d}<br>20d SMA: %{y:.4f}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Copper / Gold Ratio Timeseries & 20-Day Moving Average",
        xaxis_title="Date",
        yaxis_title="Ratio (×1000)",
        hovermode="x unified",
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def render_gate0_copper_gold_timeseries(
    raw_data: dict | None = None,
    key_prefix: str = "gate0",
) -> None:
    """Render Copper/Gold ratio time series and 20-day SMA inside Gate 0."""
    st.markdown("#### 🪙 Gate 0 — Copper / Gold Ratio Timeseries & 20-Day SMA")

    cg_df, meta, resolved_path = load_copper_gold_timeseries(raw_data)

    top_left, top_right = st.columns([4, 1])
    with top_left:
        as_of = meta.get("as_of", "N/A")
        num_dates = meta.get("num_dates", len(cg_df))
        pair_label = meta.get("pair", "HG=F/GC=F")
        src_label = str(resolved_path) if resolved_path else "Parsed_Data/copper_gold_timeseries.json"
        st.caption(
            f"Pair: `{pair_label}` | Source: `{src_label}` | As Of: `{as_of}` | Trading Days: `{num_dates}`"
        )
    with top_right:
        if callable(run_copper_gold_pipeline) and st.button(
            "🔄 Refresh Cu/Au Timeseries",
            key=f"{key_prefix}_refresh_cg_ts",
            width="stretch",
        ):
            default_parsed = (
                Path(Parsed_Data.DIR)
                if Parsed_Data is not None and getattr(Parsed_Data, "DIR", None)
                else ROOT_DIR / "Parsed_Data"
            )
            target_out = resolved_path or (default_parsed / "copper_gold_timeseries.json")
            with st.spinner("Building Copper/Gold ratio time series..."):
                run_copper_gold_pipeline(
                    lookback_days=365,
                    scale_by_1000=True,
                    output_file=target_out,
                )
            st.cache_data.clear()
            st.rerun()

    if cg_df.empty or "ratio" not in cg_df.columns:
        st.info(
            "No `copper_gold_timeseries.json` data loaded yet. Run `copper_gold_timeseries.py` "
            "or click **Refresh Cu/Au Timeseries** above to generate the time series."
        )
        return

    valid_df = cg_df.dropna(subset=["ratio"])
    if valid_df.empty:
        st.info("Copper/Gold timeseries has no valid ratio observations.")
        return

    sma_series = (
        valid_df["sma_20"].dropna() if "sma_20" in valid_df.columns else pd.Series(dtype=float)
    )
    latest = valid_df.iloc[-1]
    latest_dt = valid_df.index[-1]
    prev_ratio = float(valid_df["ratio"].iloc[-2]) if len(valid_df) >= 2 else None
    latest_ratio = float(latest["ratio"])
    latest_sma20 = float(sma_series.iloc[-1]) if not sma_series.empty else None
    spread_pct = (
        float(latest["pct_vs_sma_20"])
        if "pct_vs_sma_20" in latest and pd.notna(latest["pct_vs_sma_20"])
        else (
            ((latest_ratio - latest_sma20) / latest_sma20) * 100.0
            if latest_sma20 and latest_sma20 != 0
            else None
        )
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Cu/Au Ratio ({latest_dt.strftime('%Y-%m-%d')})",
        f"{latest_ratio:.4f}",
        delta=f"{latest_ratio - prev_ratio:+.4f}" if prev_ratio is not None else None,
    )
    c2.metric("20-Day SMA", f"{latest_sma20:.4f}" if latest_sma20 is not None else "—")
    c3.metric("Spread vs. 20d SMA", f"{spread_pct:+.2f}%" if spread_pct is not None else "—")
    c4.metric(
        "20d SMA Read",
        (
            "Above (Cyclical / Industrial)"
            if latest_sma20 is not None and latest_ratio > latest_sma20
            else ("Below (Defensive / Gold)" if latest_sma20 is not None else "—")
        ),
    )

    w_col, _ = st.columns([2, 2])
    with w_col:
        window_choice = st.selectbox(
            "Copper/Gold Chart Window",
            options=["All Available", "Last 252d (1Y)", "Last 126d (6M)", "Last 63d (3M)"],
            index=0,
            key=f"{key_prefix}_cg_window",
        )
    window_map: dict[str, int | None] = {
        "All Available": None,
        "Last 252d (1Y)": 252,
        "Last 126d (6M)": 126,
        "Last 63d (3M)": 63,
    }
    tail_n = window_map[window_choice]
    plot_df = valid_df.tail(tail_n) if tail_n else valid_df

    fig = build_copper_gold_figure(plot_df)
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_copper_gold_chart")


if __name__ == "__main__":
    st.set_page_config(page_title="Gate 0 — Copper/Gold Ratio Standalone Test", layout="wide")
    render_gate0_copper_gold_timeseries()