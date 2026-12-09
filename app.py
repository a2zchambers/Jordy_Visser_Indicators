"""
app.py — Main Streamlit Orchestrator for the Jordy Visser Macro & Regime Framework
and Modular US ETF Breadth RSI Dashboard.

Expected Project Structure:
  Jordy Visser/
  ├── app.py
  ├── ETF_Tickers/
  │   ├── xlk.py, xlp.py, xlre.py, xlu.py, xlv.py, xly.py, soxx.py, qqq.py, ...
  └── Code_Modules/
      ├── Charts/
      │   ├── dxy_20dma_chart.py
      │   └── copper_gold_chart.py
      ├── Data/
      │   └── options_spread.py
      └── UI/
          ├── etf_breadth_loader.py
          └── etf_breadth_ui.py

Setup & Run in VS Code:
  1. Ensure packages are installed in your active environment:
       pip install streamlit pandas plotly numpy yfinance requests certifi
  2. Verify ETF modules exist in ETF_Tickers/ and loader/UI modules exist in Code_Modules/UI/.
  3. Generate/refresh JSON caches via parsers or sidebar/section refresh buttons.
  4. Run from terminal:
       streamlit run app.py
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# --- Path Bootstrap ---
try:
    ROOT_DIR = Path(__file__).resolve().parent
except NameError:
    ROOT_DIR = Path.cwd()

ETF_TICKERS_DIR = ROOT_DIR / "ETF_Tickers"
CODE_MODULES_DIR = ROOT_DIR / "Code_Modules"
UI_DIR = CODE_MODULES_DIR / "UI"
CHARTS_DIR = CODE_MODULES_DIR / "Charts"
UI_CHARTS_DIR = UI_DIR / "charts"

for candidate_dir in (
    ROOT_DIR,
    ETF_TICKERS_DIR,
    CODE_MODULES_DIR,
    UI_DIR,
    CHARTS_DIR,
    UI_CHARTS_DIR,
):
    if candidate_dir.exists() and str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

# --- Core Project Imports ---
import config
from config import Parsed_Data, Source_Data
from Code_Modules.Data.combine_data import main as run_data_combination
from Code_Modules.Data.fetchers import load_all_market_data, run_all_parsers
from Code_Modules.Logic.scoring import calculate_regime_scores
from Code_Modules.Logic.signals import generate_trade_signals
from Code_Modules.UI.charts import render_all_charts
from Code_Modules.UI.dashboard import render_macro_signals
from Code_Modules.UI.tree import render_decision_tree
from Code_Modules.Utilis.helpers import append_daily_log, load_log, update_position_csv


def _load_optional_module(candidates: tuple[str, ...]) -> Any:
    for mod_name in candidates:
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    return None


ETF_BREADTH_LOADER_MOD = _load_optional_module(
    (
        "Code_Modules.UI.etf_breadth_loader",
        "etf_breadth_loader",
        "Code_Modules.Data.etf_breadth_loader",
    )
)
ETF_BREADTH_UI_MOD = _load_optional_module(
    (
        "Code_Modules.UI.etf_breadth_ui",
        "etf_breadth_ui",
        "Code_Modules.Data.etf_breadth_ui",
    )
)

SP500_RSI_MOD = _load_optional_module(("Code_Modules.Data.sp500_rsi_chart", "sp500_rsi_chart"))
run_timeseries_pipeline = getattr(SP500_RSI_MOD, "run_timeseries_pipeline", None)

BREADTH_RSI_MOD = _load_optional_module(
    (
        "Code_Modules.Data.breadth_rsi_horizons",
        "Code_Modules.Data.breadth_rsi_horizons_2",
        "Code_Modules.Data.breadth_rsi_horizons_5",
        "breadth_rsi_horizons",
        "breadth_rsi_horizons_2",
        "breadth_rsi_horizons_5",
    )
)
SP500_MARGIN_MOD = _load_optional_module(
    (
        "Code_Modules.Data.sp500_profit_margins",
        "Code_Modules.Data.sp500_profit_margins_2",
        "sp500_profit_margins",
        "sp500_profit_margins_2",
    )
)
SP500_YOY_MOD = _load_optional_module(("Code_Modules.Data.sp500_yoy_return", "sp500_yoy_return"))
CP1_MOD = _load_optional_module(("Code_Modules.Data.cp1_baa_spread", "cp1_baa_spread"))
CP2_MOD = _load_optional_module(("Code_Modules.Data.cp2_jobless_claims", "cp2_jobless_claims"))
RSI_OPTIONS_MOD = _load_optional_module(
    (
        "Code_Modules.Data.fetch_rsi_options_by_sector",
        "fetch_rsi_options_by_sector",
    )
)
OPTIONS_SPREAD_MOD = _load_optional_module(
    (
        "Code_Modules.Data.options_spread",
        "options_spread",
    )
)

MACRO_CTX_MOD = _load_optional_module(("Code_Modules.Logic.macro_context", "macro_context"))
build_macro_context = getattr(MACRO_CTX_MOD, "build_macro_context", None)
filter_and_interpret_etf_top10 = getattr(MACRO_CTX_MOD, "filter_and_interpret_etf_top10", None)
build_phase2_artifact = getattr(MACRO_CTX_MOD, "build_phase2_artifact", None)

SECTOR_CTX_MOD = _load_optional_module(("Code_Modules.Logic.sector_context", "sector_context"))
build_phase3_sector_overlay = getattr(SECTOR_CTX_MOD, "build_phase3_sector_overlay", None)

try:
    from Code_Modules.Charts.dxy_20dma_chart import (
        load_cached_dxy_20dma,
        load_cached_fed_funds,
        render_gate0_dxy_20dma,
    )
except ImportError:
    from dxy_20dma_chart import (  # type: ignore[no-redef]
        load_cached_dxy_20dma,
        load_cached_fed_funds,
        render_gate0_dxy_20dma,
    )

try:
    from Code_Modules.Charts.copper_gold_chart import (
        load_copper_gold_timeseries,
        render_gate0_copper_gold_timeseries,
    )
except ImportError:
    try:
        from Code_Modules.UI.charts.copper_gold_chart import (  # type: ignore[no-redef]
            load_copper_gold_timeseries,
            render_gate0_copper_gold_timeseries,
        )
    except ImportError:
        from copper_gold_chart import (  # type: ignore[no-redef]
            load_copper_gold_timeseries,
            render_gate0_copper_gold_timeseries,
        )

# --- Constants & Page Config ---
st.set_page_config(
    page_title="Jordy Visser Macro & Regime Framework",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DECIMALS = 3
HORIZONS_ORDERED = ("14d", "20d", "50d", "200d")
ETF_RSI_WINDOWS = (14, 20, 50, 200)
DEFAULT_ETF_MODULES = (
    "xlk",
    "xlp",
    "xlre",
    "xlu",
    "xlv",
    "xly",
    "soxx",
    "qqq",
    "xlb",
    "xlc",
    "xle",
    "xlf",
    "xli",
)
HORIZON_SPECS = [
    ("14d", "sp500_rsi", "RSI 14d"),
    ("20d", "sp500_rsi_20d", "RSI 20d"),
    ("50d", "sp500_rsi_50d", "RSI 50d"),
    ("200d", "sp500_rsi_200d", "RSI 200d"),
]
SECTOR_FALLBACK_MAP: dict[str, str] = {
    "00939": "Financial Services",
    "01398": "Financial Services",
    "VRTPX": "Fund / Index",
}
RSI_JSON_FILENAMES = [
    "sp500_rsi.json",
    "sp500_rsi_20d.json",
    "sp500_rsi_50d.json",
    "sp500_rsi_200d.json",
    "spy_rsi_options_by_sector.json",
    "spy_options_spread.json",
]


# --- Session & Path Helpers ---
def initialize_session_state() -> None:
    defaults: dict[str, Any] = {
        "last_refresh": None,
        "active_regime": None,
        "phase3_sector_refresh_token": 0,
        "etf_breadth_refresh_nonce": 0,
        "etf_breadth_last_refreshed": None,
        "etf_breadth_as_of_date": datetime.now().strftime("%Y-%m-%d"),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _parsed_dir() -> Path:
    return Path(getattr(Parsed_Data, "DIR", ROOT_DIR / "Parsed_Data"))


def _source_dir() -> Path:
    return Path(getattr(Source_Data, "DIR", ROOT_DIR / "Source_Data"))


def _etf_tickers_dir() -> Path:
    return ETF_TICKERS_DIR if ETF_TICKERS_DIR.exists() else ROOT_DIR


def _etf_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    for candidate in (ETF_TICKERS_DIR, ROOT_DIR):
        if candidate.exists() and candidate not in dirs:
            dirs.append(candidate)
    return dirs


def _search_directories() -> list[Path]:
    return [_parsed_dir(), _source_dir(), ETF_TICKERS_DIR, ROOT_DIR]


def _find_json_file(filename: str) -> Path | None:
    for folder in _search_directories():
        candidate = folder / filename
        if candidate.exists():
            return candidate
    return None


def format_json_timestamps(json_paths: list[str | Path]) -> str:
    """Return a clean display string from `computed_at`, `date`, or file mtime."""
    parts = []
    for raw_path in json_paths:
        path = Path(raw_path)
        if not path.is_absolute() and not path.exists():
            resolved = _find_json_file(path.name)
            if resolved is not None:
                path = resolved

        label = path.stem
        stamp = None

        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                raw_ts = data.get("computed_at") or data.get("date") or data.get("as_of")
                if raw_ts:
                    dt = datetime.fromisoformat(str(raw_ts))
                    stamp = (
                        dt.strftime("%Y-%m-%d %H:%M:%S")
                        if "T" in str(raw_ts) or ":" in str(raw_ts)
                        else dt.strftime("%Y-%m-%d")
                    )
            except (OSError, json.JSONDecodeError, ValueError):
                pass

            if stamp is None:
                mtime = datetime.fromtimestamp(path.stat().st_mtime)
                stamp = mtime.strftime("%Y-%m-%d %H:%M:%S")

        parts.append(f"{label}: {stamp or 'N/A'}")

    return " • ".join(parts)


def render_json_freshness_bar(
    json_paths: list[str | Path] | None = None,
    prefix: str = "JSON data updated",
) -> None:
    targets = json_paths if json_paths is not None else RSI_JSON_FILENAMES
    st.caption(f"{prefix} — {format_json_timestamps(targets)}")


def _records_to_series_df(
    records: list[dict[str, Any]],
    col_name: str,
    value_key: str = "value",
    decimals: int = DEFAULT_DECIMALS,
) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=[col_name], index=pd.DatetimeIndex([], name="date"))
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[col_name] = pd.to_numeric(df[value_key], errors="coerce")
    df = df.dropna(subset=["date", col_name]).drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date").sort_index()
    df[col_name] = df[col_name].astype(float).round(decimals)
    return df[[col_name]]


def _clear_all_dashboard_caches(bump_sector_token: bool = True) -> None:
    st.cache_data.clear()
    load_cached_dxy_20dma.clear()
    load_cached_fed_funds.clear()
    load_cached_sp500_yoy.clear()
    _cached_sector_overlay.clear()
    if bump_sector_token:
        st.session_state["phase3_sector_refresh_token"] = (
            int(st.session_state.get("phase3_sector_refresh_token", 0) or 0) + 1
        )


def _mark_refreshed() -> None:
    now_dt = datetime.now()
    st.session_state.last_refresh = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    st.session_state["etf_breadth_as_of_date"] = now_dt.strftime("%Y-%m-%d")


# --- SPY Options Spread Integration (options_spread.py + spy_options_spread.json) ---
def _load_spy_options_spread_json_fallback(filename: str = "spy_options_spread.json") -> dict[str, Any]:
    if OPTIONS_SPREAD_MOD is not None and hasattr(
        OPTIONS_SPREAD_MOD, "load_spy_options_spread_payload"
    ):
        resolved = _find_json_file(filename)
        try:
            payload = OPTIONS_SPREAD_MOD.load_spy_options_spread_payload(input_path=resolved)
            if isinstance(payload, dict) and payload:
                return payload
        except Exception:
            pass

    fpath = _find_json_file(filename)
    if fpath is not None and fpath.exists():
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _refresh_spy_options_spread_json(
    output_file: Path,
    extra_tickers: list[str] | None = None,
    min_dte: int = 14,
    max_dte: int = 45,
) -> bool:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if OPTIONS_SPREAD_MOD is not None and hasattr(
        OPTIONS_SPREAD_MOD, "build_spy_options_spread_payload"
    ):
        try:
            res = OPTIONS_SPREAD_MOD.build_spy_options_spread_payload(
                extra_tickers=extra_tickers,
                output_path=output_file,
                min_dte=min_dte,
                max_dte=max_dte,
            )
            if isinstance(res, dict) and res:
                output_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                return True
            if output_file.exists():
                return True
        except Exception:
            return False
    return False


def _contract_card_df(contract: dict[str, Any] | None) -> pd.DataFrame:
    c = contract if isinstance(contract, dict) else {}
    return pd.DataFrame(
        [
            {"Metric": "Contract", "Value": str(c.get("contract_symbol") or "—")},
            {
                "Metric": "Strike",
                "Value": f"${float(c['strike']):,.2f}" if isinstance(c.get("strike"), (int, float)) else "—",
            },
            {
                "Metric": "Bid / Ask",
                "Value": (
                    f"${float(c['bid']):.2f} / ${float(c['ask']):.2f}"
                    if isinstance(c.get("bid"), (int, float)) and isinstance(c.get("ask"), (int, float))
                    else "—"
                ),
            },
            {
                "Metric": "Mid / Last",
                "Value": (
                    f"${float(c['mid']):.4f} / ${float(c['last_price']):.2f}"
                    if isinstance(c.get("mid"), (int, float)) and isinstance(c.get("last_price"), (int, float))
                    else (
                        f"${float(c['mid']):.4f}"
                        if isinstance(c.get("mid"), (int, float))
                        else "—"
                    )
                ),
            },
            {
                "Metric": "Spread ($ / %)",
                "Value": (
                    f"${float(c['spread_dollar']):.2f} ({float(c['spread_pct']):.2f}%)"
                    if isinstance(c.get("spread_dollar"), (int, float))
                    and isinstance(c.get("spread_pct"), (int, float))
                    else "—"
                ),
            },
            {
                "Metric": "Implied Vol (IV)",
                "Value": f"{float(c['iv_pct']):.2f}%" if isinstance(c.get("iv_pct"), (int, float)) else "—",
            },
            {
                "Metric": "Volume / Open Interest",
                "Value": f"{int(c.get('volume') or 0):,} / {int(c.get('open_interest') or 0):,}",
            },
        ]
    )


def _by_ticker_spread_df(payload: dict[str, Any]) -> pd.DataFrame:
    by_ticker = payload.get("by_ticker")
    if not isinstance(by_ticker, dict) or not by_ticker:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for sym, info in by_ticker.items():
        if not isinstance(info, dict):
            continue
        s = info.get("summary") if isinstance(info.get("summary"), dict) else {}
        flags = info.get("flags") if isinstance(info.get("flags"), list) else []
        rows.append(
            {
                "Ticker": str(sym).upper(),
                "Status": info.get("status", "—"),
                "Verdict": info.get("verdict", "—"),
                "As Of": info.get("as_of_date", "—"),
                "Spot ($)": info.get("spot_price"),
                "Expiration": info.get("expiration", "—"),
                "DTE": info.get("dte"),
                "ATM Strike": info.get("atm_strike"),
                "ATM Spread (%)": s.get("avg_atm_spread_pct"),
                "ATM IV (%)": s.get("avg_atm_iv_pct"),
                "20d HV (%)": s.get("hv_20d_pct"),
                "IV-HV (pts)": s.get("iv_hv_spread_pts"),
                "Expected Move (±%)": s.get("expected_move_pct"),
                "P/C OI Ratio": s.get("put_call_oi_ratio"),
                "Skew (pts)": s.get("put_call_skew_pts"),
                "Flags": "; ".join(str(f) for f in flags) if flags else "None",
            }
        )
    return pd.DataFrame(rows)


def render_spy_options_spread_section(
    raw_data: dict[str, Any], key_prefix: str = "spy_options_spread"
) -> None:
    st.divider()
    hdr_l, hdr_r = st.columns([5, 1])
    with hdr_l:
        st.subheader("🎯 SPY Options Spread, Liquidity & Volatility Term Metrics")
    with hdr_r:
        if OPTIONS_SPREAD_MOD is not None and st.button(
            "🔄 Refresh SPY Spread", key=f"{key_prefix}_refresh_btn", width="stretch"
        ):
            target_out = _parsed_dir() / "spy_options_spread.json"
            with st.spinner("Refreshing spy_options_spread.json via options_spread.py..."):
                if _refresh_spy_options_spread_json(target_out):
                    _clear_all_dashboard_caches()
                    _mark_refreshed()
                    st.rerun()
                else:
                    st.info("Could not refresh spy_options_spread.json via options_spread.py.")

    payload = (
        raw_data.get("spy_options_spread")
        if isinstance(raw_data, dict) and isinstance(raw_data.get("spy_options_spread"), dict)
        else _load_spy_options_spread_json_fallback("spy_options_spread.json")
    )
    if not isinstance(payload, dict) or not payload:
        st.info(
            "No `spy_options_spread.json` data loaded yet. Run `python Code_Modules/Data/options_spread.py` "
            "or click **Refresh SPY Spread** above."
        )
        return

    spy_info = payload.get("spy") if isinstance(payload.get("spy"), dict) else {}
    if not spy_info and isinstance(payload.get("by_ticker"), dict):
        primary_key = str(payload.get("primary_ticker") or "SPY").upper()
        spy_info = payload["by_ticker"].get(primary_key) or payload["by_ticker"].get("SPY") or {}

    if not isinstance(spy_info, dict) or not spy_info:
        st.info("`spy_options_spread.json` is present but contains no SPY entry.")
        return

    computed_at = payload.get("computed_at") or "N/A"
    as_of_date = spy_info.get("as_of_date") or payload.get("date") or "N/A"
    exp_date = spy_info.get("expiration") or "N/A"
    dte_val = spy_info.get("dte")
    atm_strike = spy_info.get("atm_strike")
    spot_price = spy_info.get("spot_price")
    verdict = str(spy_info.get("verdict") or "N/A").upper()
    status_val = str(spy_info.get("status") or "N/A").upper()
    flags = spy_info.get("flags") if isinstance(spy_info.get("flags"), list) else []
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

    st.caption(
        f"As Of: **{as_of_date}** · Computed At: `{computed_at}` · "
        f"Expiration: **{exp_date}** (`{dte_val} DTE`) · ATM Strike: **{atm_strike}** · "
        f"Status: `{status_val}` · Verdict: **{verdict}** · "
        f"DTE Window: `{params.get('min_dte', 14)}–{params.get('max_dte', 45)}d`"
    )

    if status_val == "ERROR" and spy_info.get("error"):
        st.warning(f"SPY options spread error: {spy_info['error']}")
    if flags:
        st.warning("Active spread/liquidity flags: " + " | ".join(str(f) for f in flags))

    summary = spy_info.get("summary") if isinstance(spy_info.get("summary"), dict) else {}

    r1_1, r1_2, r1_3, r1_4, r1_5 = st.columns(5)
    r1_1.metric(
        "SPY Spot",
        f"${float(spot_price):,.2f}" if isinstance(spot_price, (int, float)) else "—",
    )
    r1_2.metric(
        "Avg ATM Spread",
        (
            f"{float(summary['avg_atm_spread_pct']):.2f}%"
            if isinstance(summary.get("avg_atm_spread_pct"), (int, float))
            else "—"
        ),
    )
    r1_3.metric(
        "Avg ATM IV",
        (
            f"{float(summary['avg_atm_iv_pct']):.2f}%"
            if isinstance(summary.get("avg_atm_iv_pct"), (int, float))
            else "—"
        ),
    )
    r1_4.metric(
        "20d Realized Vol (HV)",
        (
            f"{float(summary['hv_20d_pct']):.2f}%"
            if isinstance(summary.get("hv_20d_pct"), (int, float))
            else "—"
        ),
    )
    r1_5.metric(
        "IV - HV Spread",
        (
            f"{float(summary['iv_hv_spread_pts']):+.2f} pts"
            if isinstance(summary.get("iv_hv_spread_pts"), (int, float))
            else "—"
        ),
    )

    r2_1, r2_2, r2_3, r2_4, r2_5 = st.columns(5)
    r2_1.metric(
        "ATM Straddle Mid",
        (
            f"${float(summary['atm_straddle_mid']):.2f}"
            if isinstance(summary.get("atm_straddle_mid"), (int, float))
            else "—"
        ),
    )
    r2_2.metric(
        "Expected Move",
        (
            f"±{float(summary['expected_move_pct']):.2f}%"
            if isinstance(summary.get("expected_move_pct"), (int, float))
            else "—"
        ),
    )
    r2_3.metric(
        "ATM Total OI",
        (
            f"{int(summary['atm_total_oi']):,}"
            if isinstance(summary.get("atm_total_oi"), (int, float))
            else "—"
        ),
    )
    r2_4.metric(
        "Put / Call OI Ratio",
        (
            f"{float(summary['put_call_oi_ratio']):.3f}"
            if isinstance(summary.get("put_call_oi_ratio"), (int, float))
            else "—"
        ),
        help=(
            f"Near-ATM Vol: C {int(summary.get('near_atm_call_vol') or 0):,} / "
            f"P {int(summary.get('near_atm_put_vol') or 0):,} | "
            f"Near-ATM OI: C {int(summary.get('near_atm_call_oi') or 0):,} / "
            f"P {int(summary.get('near_atm_put_oi') or 0):,}"
        ),
    )
    r2_5.metric(
        "Put / Call Skew",
        (
            f"{float(summary['put_call_skew_pts']):+.2f} pts"
            if isinstance(summary.get("put_call_skew_pts"), (int, float))
            else "—"
        ),
    )

    c_call, c_put = st.columns(2)
    with c_call:
        st.markdown("##### ATM Call Contract")
        st.dataframe(_contract_card_df(spy_info.get("atm_call")), width="stretch", hide_index=True)
    with c_put:
        st.markdown("##### ATM Put Contract")
        st.dataframe(_contract_card_df(spy_info.get("atm_put")), width="stretch", hide_index=True)

    tkr_df = _by_ticker_spread_df(payload)
    if not tkr_df.empty and len(tkr_df) > 1:
        with st.expander(f"📋 Multi-Ticker Options Spread Summary ({len(tkr_df)} tickers)", expanded=False):
            st.dataframe(
                tkr_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Spot ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "ATM Strike": st.column_config.NumberColumn(format="$%.2f"),
                    "ATM Spread (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "ATM IV (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "20d HV (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "IV-HV (pts)": st.column_config.NumberColumn(format="%+.2f"),
                    "Expected Move (±%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "P/C OI Ratio": st.column_config.NumberColumn(format="%.3f"),
                    "Skew (pts)": st.column_config.NumberColumn(format="%+.2f"),
                },
            )


# --- Modular ETF Breadth Integration (ETF_Tickers/ + Code_Modules/UI/) ---
def _discover_etf_modules() -> list[str]:
    discovered: list[str] = []

    def _add_name(raw_name: Any) -> None:
        clean = str(raw_name or "").strip()
        if clean.endswith(".py"):
            clean = clean[:-3]
        clean = clean.lower()
        if clean and not clean.startswith("_") and clean not in discovered:
            discovered.append(clean)

    if ETF_BREADTH_LOADER_MOD is not None and hasattr(ETF_BREADTH_LOADER_MOD, "discover_etf_modules"):
        for folder in _etf_search_dirs():
            try:
                mods = ETF_BREADTH_LOADER_MOD.discover_etf_modules(search_dir=folder)
                if isinstance(mods, (list, tuple, set)):
                    for m in mods:
                        _add_name(m)
            except TypeError:
                try:
                    mods = ETF_BREADTH_LOADER_MOD.discover_etf_modules(str(folder))
                    if isinstance(mods, (list, tuple, set)):
                        for m in mods:
                            _add_name(m)
                except Exception:
                    pass
            except Exception:
                pass

    configured_defaults = tuple(
        str(m).lower()
        for m in getattr(ETF_BREADTH_LOADER_MOD, "DEFAULT_ETF_MODULES", DEFAULT_ETF_MODULES)
    )
    for folder in _etf_search_dirs():
        for m in configured_defaults:
            if (folder / f"{m}.py").exists():
                _add_name(m)
        for py_file in sorted(folder.glob("*.py")):
            stem = py_file.stem.lower()
            if stem.startswith("_") or stem in {
                "app",
                "config",
                "etf_breadth_loader",
                "etf_breadth_ui",
            }:
                continue
            _add_name(stem)

    return discovered


def _load_etf_module_from_dirs(module_name: str) -> Any:
    clean = str(module_name).strip().lower()
    if clean.endswith(".py"):
        clean = clean[:-3]

    for folder in _etf_search_dirs():
        py_path = folder / f"{clean}.py"
        if not py_path.exists():
            continue
        spec = importlib.util.spec_from_file_location(f"etf_ticker_{clean}", py_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

    return _load_optional_module((f"ETF_Tickers.{clean}", clean))


def _fallback_rsi_series(closes: pd.Series, window: int) -> pd.Series:
    s = pd.to_numeric(closes, errors="coerce").dropna()
    if len(s) <= window:
        return pd.Series(dtype=float)
    delta = s.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta.clip(upper=0.0))
    avg_gain = gains.rolling(window=window, min_periods=window).mean()
    avg_loss = losses.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


@st.cache_data(show_spinner=False)
def _fallback_cached_etf_breadth(
    module_names: tuple[str, ...],
    windows: tuple[int, ...],
    period: str,
    refresh_nonce: int,
    as_of_date: str,
) -> dict[str, Any]:
    _ = refresh_nonce
    if not module_names:
        return {
            "as_of_date": as_of_date,
            "holdings_df": pd.DataFrame(),
            "summary_df": pd.DataFrame(),
            "missing_tickers": [],
        }

    etf_dir = _etf_tickers_dir()

    if ETF_BREADTH_LOADER_MOD is not None and hasattr(
        ETF_BREADTH_LOADER_MOD, "calculate_etf_breadth_metrics"
    ):
        defs = None
        if hasattr(ETF_BREADTH_LOADER_MOD, "load_etf_definitions"):
            try:
                defs = ETF_BREADTH_LOADER_MOD.load_etf_definitions(
                    module_names=list(module_names), search_dir=etf_dir
                )
            except TypeError:
                defs = ETF_BREADTH_LOADER_MOD.load_etf_definitions(list(module_names))
            except Exception:
                defs = None

        try:
            res = ETF_BREADTH_LOADER_MOD.calculate_etf_breadth_metrics(
                etf_definitions=defs,
                windows=windows,
                period=period,
                refresh_nonce=refresh_nonce,
            )
            if isinstance(res, dict):
                h_df = res.get("holdings_df")
                s_df = res.get("summary_df")
                if isinstance(h_df, pd.DataFrame) and not h_df.empty and "As Of Date" not in h_df.columns:
                    h_df = h_df.copy()
                    h_df.insert(0, "As Of Date", as_of_date)
                if isinstance(s_df, pd.DataFrame) and not s_df.empty and "As Of Date" not in s_df.columns:
                    s_df = s_df.copy()
                    s_df.insert(0, "As Of Date", as_of_date)
                res["holdings_df"] = h_df
                res["summary_df"] = s_df
                res.setdefault("as_of_date", as_of_date)
                return res
        except TypeError:
            try:
                res = ETF_BREADTH_LOADER_MOD.calculate_etf_breadth_metrics(
                    module_names=list(module_names),
                    search_dir=etf_dir,
                    windows=windows,
                    period=period,
                    refresh_nonce=refresh_nonce,
                )
                if isinstance(res, dict):
                    h_df = res.get("holdings_df")
                    s_df = res.get("summary_df")
                    if isinstance(h_df, pd.DataFrame) and not h_df.empty and "As Of Date" not in h_df.columns:
                        h_df = h_df.copy()
                        h_df.insert(0, "As Of Date", as_of_date)
                    if isinstance(s_df, pd.DataFrame) and not s_df.empty and "As Of Date" not in s_df.columns:
                        s_df = s_df.copy()
                        s_df.insert(0, "As Of Date", as_of_date)
                    res["holdings_df"] = h_df
                    res["summary_df"] = s_df
                    res.setdefault("as_of_date", as_of_date)
                    return res
            except Exception:
                pass
        except Exception:
            pass

    definitions: list[dict[str, Any]] = []
    unique_yf_map: dict[str, str] = {}
    for mod_name in module_names:
        mod = _load_etf_module_from_dirs(mod_name)
        if mod is None or not hasattr(mod, "HOLDINGS"):
            continue
        etf_sym = str(getattr(mod, "ETF_SYMBOL", mod_name)).strip().upper()
        sector = str(getattr(mod, "SECTOR_NAME", "Unknown")).strip()
        holdings = list(getattr(mod, "HOLDINGS") or [])
        if not holdings:
            continue
        definitions.append({"etf": etf_sym, "sector": sector, "holdings": holdings})
        for h in holdings:
            tkr = str(h.get("ticker") or "").strip().upper()
            if tkr:
                unique_yf_map[tkr] = tkr.replace(".", "-")

    if not definitions or not unique_yf_map:
        return {
            "as_of_date": as_of_date,
            "holdings_df": pd.DataFrame(),
            "summary_df": pd.DataFrame(),
            "missing_tickers": [],
        }

    yf_symbols = sorted(set(unique_yf_map.values()))
    df_prices = yf.download(
        tickers=yf_symbols,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    yf_closes: dict[str, pd.Series] = {}
    if isinstance(df_prices, pd.DataFrame) and not df_prices.empty:
        if isinstance(df_prices.columns, pd.MultiIndex):
            lvl0 = set(df_prices.columns.get_level_values(0))
            for sym in yf_symbols:
                if sym in lvl0 and "Close" in df_prices[sym]:
                    s = pd.to_numeric(df_prices[sym]["Close"], errors="coerce").dropna()
                    if not s.empty:
                        yf_closes[sym] = s
        elif "Close" in df_prices.columns:
            s = pd.to_numeric(df_prices["Close"], errors="coerce").dropna()
            if not s.empty:
                yf_closes[yf_symbols[0]] = s

    closes_by_tkr = {
        tkr: yf_closes[yf_sym]
        for tkr, yf_sym in unique_yf_map.items()
        if yf_sym in yf_closes
    }
    missing = sorted(t for t in unique_yf_map if t not in closes_by_tkr)

    h_rows: list[dict[str, Any]] = []
    s_rows: list[dict[str, Any]] = []
    for item in definitions:
        etf_sym = item["etf"]
        sector = item["sector"]
        sub_rows: list[dict[str, Any]] = []
        for h in item["holdings"]:
            tkr = str(h.get("ticker") or "").strip().upper()
            closes = closes_by_tkr.get(tkr, pd.Series(dtype=float))
            row: dict[str, Any] = {
                "As Of Date": as_of_date,
                "ETF": etf_sym,
                "Sector": sector,
                "Ticker": tkr,
                "Company": h.get("company", tkr),
                "Weight (%)": float(h.get("weight", 0.0)),
                "Bars": int(len(closes)),
            }
            for w in windows:
                rsi_s = _fallback_rsi_series(closes, w).dropna()
                row[f"RSI {w}d"] = round(float(rsi_s.iloc[-1]), 2) if not rsi_s.empty else np.nan
            h_rows.append(row)
            sub_rows.append(row)

        sub_df = pd.DataFrame(sub_rows)
        s_row: dict[str, Any] = {
            "As Of Date": as_of_date,
            "ETF": etf_sym,
            "Sector": sector,
            "Holdings Count": int(len(sub_df)),
        }
        for w in windows:
            col = f"RSI {w}d"
            valid = sub_df.dropna(subset=[col, "Weight (%)"]).copy()
            if valid.empty:
                s_row[f"Weighted RSI {w}d"] = np.nan
                s_row[f"Mean RSI {w}d"] = np.nan
                s_row[f"Median RSI {w}d"] = np.nan
                s_row[f"% > 50 ({w}d)"] = np.nan
                continue
            w_sum = float(valid["Weight (%)"].sum())
            s_row[f"Weighted RSI {w}d"] = round(
                float((valid[col] * valid["Weight (%)"]).sum() / w_sum)
                if w_sum > 0
                else float(valid[col].mean()),
                2,
            )
            s_row[f"Mean RSI {w}d"] = round(float(valid[col].mean()), 2)
            s_row[f"Median RSI {w}d"] = round(float(valid[col].median()), 2)
            s_row[f"% > 50 ({w}d)"] = round(float((valid[col] > 50.0).mean() * 100.0), 1)
        s_rows.append(s_row)

    return {
        "as_of_date": as_of_date,
        "holdings_df": pd.DataFrame(h_rows),
        "summary_df": pd.DataFrame(s_rows),
        "missing_tickers": missing,
    }


def _fallback_build_etf_breadth_chart(
    summary_df: pd.DataFrame, metric_col: str, as_of_date: str
) -> go.Figure:
    plot_df = summary_df.dropna(subset=[metric_col]).sort_values(metric_col, ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df[metric_col],
            y=plot_df["ETF"],
            orientation="h",
            text=plot_df[metric_col].map(lambda v: f"{v:.2f}"),
            textposition="outside",
        )
    )
    for level, dash_style in ((30, "dot"), (50, "dash"), (70, "dot")):
        fig.add_vline(x=level, line_width=1.2, line_dash=dash_style)
    fig.update_layout(
        title=f"Modular ETF Breadth — {metric_col} (As Of {as_of_date})",
        xaxis_title=metric_col,
        yaxis_title="ETF",
        xaxis=dict(range=[0, 100]),
        height=max(340, 38 * max(len(plot_df), 4) + 100),
        margin=dict(l=20, r=40, t=50, b=35),
    )
    return fig


def render_modular_etf_breadth_section(
    period: str = "2y",
    key_prefix: str = "etf_breadth",
) -> None:
    st.divider()
    try:
        nonce_key = f"{key_prefix}_refresh_nonce"
        ts_key = f"{key_prefix}_last_refreshed"
        as_of_key = f"{key_prefix}_as_of_date"
        if nonce_key not in st.session_state:
            st.session_state[nonce_key] = 0
        if ts_key not in st.session_state:
            st.session_state[ts_key] = None
        if as_of_key not in st.session_state:
            st.session_state[as_of_key] = (
                st.session_state.get("etf_breadth_as_of_date")
                or datetime.now().strftime("%Y-%m-%d")
            )

        as_of_date = str(st.session_state[as_of_key])
        st.subheader(
            f"🧩 Modular US ETF Breadth RSI (Top-10 Holdings · 14d / 20d / 50d / 200d) — As Of {as_of_date}"
        )

        modules = _discover_etf_modules()

        if ETF_BREADTH_UI_MOD is not None and hasattr(
            ETF_BREADTH_UI_MOD, "render_etf_breadth_section"
        ):
            try:
                ETF_BREADTH_UI_MOD.render_etf_breadth_section(
                    module_names=modules,
                    search_dir=_etf_tickers_dir(),
                    windows=ETF_RSI_WINDOWS,
                    period=period,
                    key_prefix=key_prefix,
                    as_of_date=as_of_date,
                )
                return
            except TypeError:
                try:
                    ETF_BREADTH_UI_MOD.render_etf_breadth_section(
                        module_names=modules,
                        search_dir=_etf_tickers_dir(),
                        windows=ETF_RSI_WINDOWS,
                        period=period,
                        key_prefix=key_prefix,
                    )
                    return
                except TypeError:
                    try:
                        ETF_BREADTH_UI_MOD.render_etf_breadth_section(
                            module_names=modules,
                            windows=ETF_RSI_WINDOWS,
                            period=period,
                        )
                        return
                    except Exception:
                        pass
                except Exception:
                    pass
            except Exception:
                pass

        c_agg, c_win, c_btn = st.columns([2, 2, 1.5])
        with c_agg:
            agg_choice = st.selectbox(
                "Aggregation Metric",
                options=["Weighted RSI", "Mean RSI", "Median RSI"],
                key=f"{key_prefix}_agg_choice",
            )
        with c_win:
            win_choice = st.selectbox(
                "Lookback Window",
                options=list(ETF_RSI_WINDOWS),
                format_func=lambda w: f"{w}d",
                key=f"{key_prefix}_window_choice",
            )
        with c_btn:
            st.write("")
            if st.button("⚡ Quick Refresh", key=f"{key_prefix}_quick_refresh", width="stretch"):
                now_dt = datetime.now()
                st.session_state[nonce_key] = int(st.session_state[nonce_key]) + 1
                st.session_state[ts_key] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
                st.session_state[as_of_key] = now_dt.strftime("%Y-%m-%d")
                st.session_state["etf_breadth_as_of_date"] = now_dt.strftime("%Y-%m-%d")

        nonce = int(st.session_state[nonce_key])
        last_ref = st.session_state[ts_key] or "Initial load"
        as_of_date = str(st.session_state[as_of_key])
        st.caption(
            f"As Of Date: **{as_of_date}** · Folder: `{_etf_tickers_dir().name}/` · "
            f"Discovered ETF Modules: **{len(modules)}** "
            f"(`{', '.join(modules) if modules else 'None'}`) · Refresh Nonce: `{nonce}` · "
            f"Last Refreshed: **{last_ref}**"
        )

        if not modules:
            st.info(
                f"No ETF modules found in `{_etf_tickers_dir()}` yet (e.g., `xlk.py`, `xlp.py`, "
                "`xlre.py`, `xlu.py`, `xlv.py`, `xly.py`, `soxx.py`, `qqq.py`, `xlb.py`, `xlc.py`, "
                "`xle.py`, `xlf.py`, `xli.py`)."
            )
            return

        payload = _fallback_cached_etf_breadth(
            module_names=tuple(modules),
            windows=ETF_RSI_WINDOWS,
            period=period,
            refresh_nonce=nonce,
            as_of_date=as_of_date,
        )

        missing = payload.get("missing_tickers") or []
        if missing:
            st.warning(f"Missing or incomplete price history for tickers: {', '.join(missing)}")

        summary_df: pd.DataFrame = payload.get("summary_df", pd.DataFrame())
        holdings_df: pd.DataFrame = payload.get("holdings_df", pd.DataFrame())
        metric_col = f"{agg_choice} {win_choice}d"

        if (
            summary_df.empty
            or metric_col not in summary_df.columns
            or summary_df[metric_col].dropna().empty
        ):
            st.info(f"No valid ETF breadth RSI data available for {metric_col}.")
            return

        st.plotly_chart(
            _fallback_build_etf_breadth_chart(summary_df, metric_col, as_of_date=as_of_date),
            width="stretch",
            key=f"{key_prefix}_chart_{nonce}_{win_choice}",
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        if isinstance(holdings_df, pd.DataFrame) and not holdings_df.empty:
            with st.expander("📋 Constituent Holdings RSI Breakdown", expanded=False):
                etf_sel = st.selectbox(
                    "Select ETF",
                    options=sorted(holdings_df["ETF"].dropna().unique().tolist()),
                    key=f"{key_prefix}_etf_select",
                )
                st.dataframe(
                    holdings_df[holdings_df["ETF"] == etf_sel],
                    width="stretch",
                    hide_index=True,
                )
    except Exception as exc:
        st.error(f"Modular ETF breadth section encountered an error: {exc}")
        st.info("Continuing with remaining dashboard modules safely.")


# --- RSI Options By Sector Integration (spy_rsi_options_by_sector.json) ---
def _flatten_rsi_options_contracts(payload: dict[str, Any]) -> pd.DataFrame:
    by_sector = payload.get("by_sector")
    if not isinstance(by_sector, dict) or not by_sector:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for sector_name, tickers_map in by_sector.items():
        if not isinstance(tickers_map, dict):
            continue
        for ticker_sym, t_info in tickers_map.items():
            if not isinstance(t_info, dict):
                continue
            sig = t_info.get("signal", "—")
            rsi_val = t_info.get("rsi")
            spot_val = t_info.get("spotPrice")
            contracts = t_info.get("contracts")
            if not isinstance(contracts, list) or not contracts:
                rows.append(
                    {
                        "Sector": str(sector_name),
                        "Ticker": str(ticker_sym).upper(),
                        "Signal": sig,
                        "RSI 14d": rsi_val,
                        "Spot Price": spot_val,
                        "Expiration": "—",
                        "Type": "—",
                        "Strike": np.nan,
                        "Last": np.nan,
                        "Bid": np.nan,
                        "Ask": np.nan,
                        "Mid": np.nan,
                        "Spread": np.nan,
                        "Spread % Mid": np.nan,
                        "Spread % Ask": np.nan,
                        "Volume": np.nan,
                        "Open Interest": np.nan,
                        "IV": np.nan,
                    }
                )
                continue

            for c in contracts:
                if not isinstance(c, dict):
                    continue
                iv_raw = c.get("impliedVolatility")
                iv_pct = (
                    round(float(iv_raw) * 100.0, 2)
                    if isinstance(iv_raw, (int, float)) and pd.notna(iv_raw)
                    else np.nan
                )
                rows.append(
                    {
                        "Sector": str(sector_name),
                        "Ticker": str(ticker_sym).upper(),
                        "Signal": sig,
                        "RSI 14d": rsi_val,
                        "Spot Price": spot_val,
                        "Expiration": c.get("expiration", "—"),
                        "Type": str(c.get("type", "—")).upper(),
                        "Strike": c.get("strike"),
                        "Last": c.get("lastPrice"),
                        "Bid": c.get("bid"),
                        "Ask": c.get("ask"),
                        "Mid": c.get("midPrice"),
                        "Spread": c.get("spread"),
                        "Spread % Mid": c.get("spreadPctMid"),
                        "Spread % Ask": c.get("spreadPctAsk"),
                        "Volume": c.get("volume"),
                        "Open Interest": c.get("openInterest"),
                        "IV (%)": iv_pct,
                    }
                )

    return pd.DataFrame(rows)


def _spread_summary_to_df(payload: dict[str, Any]) -> pd.DataFrame:
    spread_map = payload.get("spread_by_ticker")
    if not isinstance(spread_map, dict) or not spread_map:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for ticker_sym, info in spread_map.items():
        if not isinstance(info, dict):
            continue
        exps = info.get("expirations")
        exp_str = ", ".join(str(e) for e in exps) if isinstance(exps, list) and exps else "—"
        rows.append(
            {
                "Ticker": str(ticker_sym).upper(),
                "Sector": info.get("sector", "—"),
                "Expirations": exp_str,
                "Contracts": info.get("contracts"),
                "Valid Quotes": info.get("valid_quote_contracts"),
                "Avg Spread ($)": info.get("avg_spread"),
                "Median Spread ($)": info.get("median_spread"),
                "Min Spread ($)": info.get("min_spread"),
                "Avg Spread % Mid": info.get("avg_spread_pct_mid"),
            }
        )

    return pd.DataFrame(rows)


def _refresh_rsi_options_json(output_file: Path) -> bool:
    if RSI_OPTIONS_MOD is None:
        return False
    output_file.parent.mkdir(parents=True, exist_ok=True)
    for fn_name in (
        "build_spy_rsi_options_by_sector_payload",
        "build_rsi_options_by_sector",
        "run_pipeline",
        "main",
    ):
        fn = getattr(RSI_OPTIONS_MOD, fn_name, None)
        if not callable(fn):
            continue
        try:
            res = fn(output_path=output_file)
            if isinstance(res, dict) and res:
                output_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                return True
            if output_file.exists():
                return True
        except TypeError:
            try:
                res = fn()
                if isinstance(res, dict) and res:
                    output_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                    return True
                if output_file.exists():
                    return True
            except Exception:
                continue
        except Exception:
            continue
    return False


def render_rsi_options_by_sector_section(
    raw_data: dict[str, Any], key_prefix: str = "rsi_options_sector"
) -> None:
    st.divider()
    hdr_l, hdr_r = st.columns([5, 1])
    with hdr_l:
        st.subheader("🧾 Oversold / Overbought RSI Options Chains & Spreads by Sector")
    with hdr_r:
        if RSI_OPTIONS_MOD is not None and st.button(
            "🔄 Refresh Options JSON", key=f"{key_prefix}_refresh_btn", width="stretch"
        ):
            target_out = _parsed_dir() / "spy_rsi_options_by_sector.json"
            with st.spinner("Refreshing spy_rsi_options_by_sector.json..."):
                if _refresh_rsi_options_json(target_out):
                    _clear_all_dashboard_caches()
                    _mark_refreshed()
                    st.rerun()
                else:
                    st.info("Could not invoke refresh helper from fetch_rsi_options_by_sector.py.")

    payload = raw_data.get("rsi_options_by_sector") if isinstance(raw_data, dict) else None
    if not isinstance(payload, dict) or not payload:
        st.info(
            "No `spy_rsi_options_by_sector.json` data loaded yet. Place `spy_rsi_options_by_sector.json` "
            "in `Parsed_Data/`, `Source_Data/`, or the project root and refresh."
        )
        return

    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    thresholds = payload.get("thresholds") if isinstance(payload.get("thresholds"), dict) else {}
    q_defaults = (
        payload.get("option_query_defaults")
        if isinstance(payload.get("option_query_defaults"), dict)
        else {}
    )

    as_of = payload.get("as_of") or "N/A"
    computed_at = payload.get("computed_at") or "N/A"
    os_max = thresholds.get("oversold_max", 30.0)
    ob_min = thresholds.get("overbought_min", 70.0)
    st.caption(
        f"As Of: **{as_of}** · Computed At: `{computed_at}` · "
        f"RSI Thresholds: `< {os_max}` (Oversold) / `> {ob_min}` (Overbought) · "
        f"Query Defaults: `max_exp={q_defaults.get('max_expirations', 2)}`, "
        f"`near_spot={q_defaults.get('near_spot_pct', 0.08)}`, "
        f"`top_strikes={q_defaults.get('top_strikes_per_side', 5)}`"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Option Rows", int(summary.get("row_count", 0)))
    k2.metric("Unique Tickers", int(summary.get("unique_tickers", 0)))
    k3.metric("Oversold Rows", int(summary.get("oversold_rows", 0)))
    k4.metric("Overbought Rows", int(summary.get("overbought_rows", 0)))
    k5.metric("Flagged RSI Rows", int(summary.get("flagged_rsi_rows", 0)))

    spread_df = _spread_summary_to_df(payload)
    contracts_df = _flatten_rsi_options_contracts(payload)

    sector_list = sorted(
        {
            str(s)
            for s in (
                (summary.get("sectors") or [])
                + (spread_df["Sector"].dropna().tolist() if not spread_df.empty else [])
                + (contracts_df["Sector"].dropna().tolist() if not contracts_df.empty else [])
            )
            if str(s).strip()
        }
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        selected_sector = st.selectbox(
            "Sector",
            options=["All Sectors"] + sector_list,
            index=0,
            key=f"{key_prefix}_sector",
        )
    with f2:
        selected_signal = st.selectbox(
            "RSI Signal",
            options=["All Signals", "oversold", "overbought"],
            index=0,
            key=f"{key_prefix}_signal",
        )
    with f3:
        ticker_filter = (
            st.text_input("Filter Ticker", value="", key=f"{key_prefix}_ticker")
            .strip()
            .upper()
        )

    if not spread_df.empty:
        s_view = spread_df.copy()
        if selected_sector != "All Sectors":
            s_view = s_view[s_view["Sector"] == selected_sector]
        if ticker_filter:
            s_view = s_view[s_view["Ticker"].str.contains(ticker_filter, na=False)]
        if selected_signal != "All Signals" and not contracts_df.empty:
            sig_tkrs = set(
                contracts_df[contracts_df["Signal"] == selected_signal]["Ticker"].dropna().unique()
            )
            s_view = s_view[s_view["Ticker"].isin(sig_tkrs)]

        st.markdown("##### Bid/Ask Spread Summary by Ticker")
        st.dataframe(
            s_view,
            width="stretch",
            hide_index=True,
            column_config={
                "Contracts": st.column_config.NumberColumn(format="%d"),
                "Valid Quotes": st.column_config.NumberColumn(format="%d"),
                "Avg Spread ($)": st.column_config.NumberColumn(format="$%.4f"),
                "Median Spread ($)": st.column_config.NumberColumn(format="$%.3f"),
                "Min Spread ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Avg Spread % Mid": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    if not contracts_df.empty:
        c_view = contracts_df.copy()
        if selected_sector != "All Sectors":
            c_view = c_view[c_view["Sector"] == selected_sector]
        if selected_signal != "All Signals":
            c_view = c_view[c_view["Signal"] == selected_signal]
        if ticker_filter:
            c_view = c_view[c_view["Ticker"].str.contains(ticker_filter, na=False)]

        with st.expander(
            f"📋 Option Contracts Breakdown ({len(c_view)} of {len(contracts_df)} rows)",
            expanded=False,
        ):
            d1, d2 = st.columns(2)
            with d1:
                exp_options = ["All Expirations"] + sorted(
                    e for e in c_view["Expiration"].dropna().unique().tolist() if e != "—"
                )
                exp_sel = st.selectbox(
                    "Expiration", options=exp_options, index=0, key=f"{key_prefix}_exp"
                )
            with d2:
                type_options = ["All Types"] + sorted(
                    t for t in c_view["Type"].dropna().unique().tolist() if t != "—"
                )
                type_sel = st.selectbox(
                    "Option Type", options=type_options, index=0, key=f"{key_prefix}_type"
                )

            if exp_sel != "All Expirations":
                c_view = c_view[c_view["Expiration"] == exp_sel]
            if type_sel != "All Types":
                c_view = c_view[c_view["Type"] == type_sel]

            st.dataframe(
                c_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "RSI 14d": st.column_config.NumberColumn(format="%.1f"),
                    "Spot Price": st.column_config.NumberColumn(format="$%.2f"),
                    "Strike": st.column_config.NumberColumn(format="$%.2f"),
                    "Last": st.column_config.NumberColumn(format="$%.2f"),
                    "Bid": st.column_config.NumberColumn(format="$%.2f"),
                    "Ask": st.column_config.NumberColumn(format="$%.2f"),
                    "Mid": st.column_config.NumberColumn(format="$%.3f"),
                    "Spread": st.column_config.NumberColumn(format="$%.3f"),
                    "Spread % Mid": st.column_config.NumberColumn(format="%.2f%%"),
                    "Spread % Ask": st.column_config.NumberColumn(format="%.2f%%"),
                    "Volume": st.column_config.NumberColumn(format="%.0f"),
                    "Open Interest": st.column_config.NumberColumn(format="%.0f"),
                    "IV (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )


# --- Checkpoint Refreshers & Evaluators ---
def _refresh_baa10y_from_module(
    lookback_days: int = 365, output_file: Path | None = None
) -> Path | None:
    if CP1_MOD is None:
        return None
    out_path = output_file or (_parsed_dir() / "baa10y_data.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(CP1_MOD, "fetch_csv") and hasattr(CP1_MOD, "parse"):
        try:
            csv_text = CP1_MOD.fetch_csv(lookback_days=lookback_days)
        except TypeError:
            default_url = getattr(
                CP1_MOD, "URL", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y"
            )
            csv_text = CP1_MOD.fetch_csv(default_url)
        try:
            payload = CP1_MOD.parse(csv_text, lookback_days=lookback_days)
        except TypeError:
            payload = CP1_MOD.parse(csv_text)
        if isinstance(payload, dict) and payload:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return out_path

    if hasattr(CP1_MOD, "run_cp1_pipeline"):
        CP1_MOD.run_cp1_pipeline(lookback_days=lookback_days, output_path=out_path, refresh=True)
        return out_path

    return None


def _refresh_jobless_claims_from_module(
    lookback_days: int = 365, output_file: Path | None = None
) -> Path | None:
    if CP2_MOD is None:
        return None
    out_path = output_file or (_parsed_dir() / "jobless_claims_data.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(CP2_MOD, "run_cp2_pipeline"):
        CP2_MOD.run_cp2_pipeline(lookback_days=lookback_days, output_path=out_path, refresh=True)
        return out_path

    if hasattr(CP2_MOD, "fetch_csv") and hasattr(CP2_MOD, "parse"):
        csv_text = CP2_MOD.fetch_csv(lookback_days=lookback_days)
        payload = CP2_MOD.parse(csv_text, lookback_days=lookback_days)
        if isinstance(payload, dict) and payload:
            if hasattr(CP2_MOD, "build_jobless_snapshot"):
                payload["snapshot"] = CP2_MOD.build_jobless_snapshot(payload)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return out_path

    return None


def evaluate_cp1_baa_spread_fallback(baa_payload: dict | None) -> dict[str, Any]:
    if CP1_MOD is not None and hasattr(CP1_MOD, "evaluate_cp1_baa_spread"):
        return CP1_MOD.evaluate_cp1_baa_spread(baa_payload or {})

    records = (
        (baa_payload.get("timeseries") or baa_payload.get("observations") or [])
        if isinstance(baa_payload, dict)
        else []
    )
    if not records:
        return {
            "checkpoint": "CP1",
            "name": "BAA-10Y Credit Spread",
            "status": "UNKNOWN",
            "passed": False,
            "freshness": "N/A",
            "as_of": None,
            "latest_bps": None,
            "latest_pct": None,
            "daily_change_bps": None,
            "widening_streak_days": 0,
            "days_below_500_bps": 0,
            "mean_90d_bps": None,
            "z_score_90d": None,
            "triggers": ["No BAA10Y time series or observations found."],
            "summary": "UNKNOWN — Missing BAA10Y data.",
            "series_df": pd.DataFrame(),
        }

    df = pd.DataFrame(records)
    val_col = (
        "bps"
        if "bps" in df.columns and df["bps"].notna().any()
        else ("value" if "value" in df.columns else "close")
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["raw_val"] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["date", "raw_val"]).drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    df["bps"] = (
        df["raw_val"] * 100.0
        if (val_col != "bps" and float(df["raw_val"].median()) < 25.0)
        else df["raw_val"]
    )
    df["daily_diff_bps"] = df["bps"].diff()
    df["sma_90_bps"] = df["bps"].rolling(window=90, min_periods=10).mean()
    df["std_90_bps"] = df["bps"].rolling(window=90, min_periods=10).std(ddof=1)
    df["z_score_90d"] = (df["bps"] - df["sma_90_bps"]) / df["std_90_bps"].replace(0, np.nan)

    latest = df.iloc[-1]
    latest_bps = float(latest["bps"])
    daily_change = float(latest["daily_diff_bps"]) if pd.notna(latest["daily_diff_bps"]) else 0.0
    mean_90d = float(latest["sma_90_bps"]) if pd.notna(latest["sma_90_bps"]) else None
    z_90d = float(latest["z_score_90d"]) if pd.notna(latest["z_score_90d"]) else None

    widening_streak = 0
    for diff_val in reversed(df["daily_diff_bps"].dropna().tolist()):
        if diff_val > 0:
            widening_streak += 1
        else:
            break

    days_below_500 = 0
    for bps_val in reversed(df["bps"].tolist()):
        if bps_val < 500.0:
            days_below_500 += 1
        else:
            break

    freshness = "STALE-EXTREME" if days_below_500 >= 60 else "FRESH"
    triggers: list[str] = []
    if latest_bps >= 600.0:
        triggers.append(f"Absolute red line breached ({latest_bps:.1f} bps >= 600 bps)")
    if widening_streak >= 3:
        triggers.append(f"Widening {widening_streak} consecutive sessions (>= 3d rule)")
    if z_90d is not None and z_90d > 2.0:
        triggers.append(f"90d Z-score {z_90d:+.2f}σ (> +2.0σ threshold)")

    is_red = bool(triggers)
    return {
        "checkpoint": "CP1",
        "name": "BAA-10Y Credit Spread",
        "status": "RED" if is_red else "GREEN",
        "passed": not is_red,
        "freshness": freshness,
        "as_of": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
        "latest_bps": round(latest_bps, 2),
        "latest_pct": round(latest_bps / 100.0, 4),
        "daily_change_bps": round(daily_change, 2),
        "widening_streak_days": widening_streak,
        "days_below_500_bps": days_below_500,
        "mean_90d_bps": round(mean_90d, 2) if mean_90d is not None else None,
        "z_score_90d": round(z_90d, 3) if z_90d is not None else None,
        "triggers": triggers,
        "summary": (
            f"RED (VETO) — {'; '.join(triggers)}"
            if is_red
            else f"GREEN — {latest_bps:.1f} bps ({latest_bps / 100.0:.2f}%), streak: {widening_streak}d [{freshness}]"
        ),
        "series_df": df,
    }


def evaluate_cp2_jobless_claims_fallback(claims_payload: dict | None) -> dict[str, Any]:
    if CP2_MOD is not None and hasattr(CP2_MOD, "evaluate_cp2_jobless_claims"):
        return CP2_MOD.evaluate_cp2_jobless_claims(claims_payload or {})

    records = (
        (claims_payload.get("timeseries") or claims_payload.get("observations") or [])
        if isinstance(claims_payload, dict)
        else []
    )
    empty_res = {
        "checkpoint": "CP2",
        "name": "Initial Jobless Claims",
        "status": "UNKNOWN",
        "passed": False,
        "as_of": None,
        "latest_claims": None,
        "latest_claims_k": None,
        "weekly_change": None,
        "weekly_change_k": None,
        "rising_streak_weeks": 0,
        "mean_52w_k": None,
        "std_52w_k": None,
        "z_score_52w": None,
        "triggers": ["No ICSA / jobless claims observations found."],
        "summary": "UNKNOWN — Missing jobless claims data.",
        "snapshot": {"as_of": None, "recent_4_weeks": []},
        "series_df": pd.DataFrame(),
    }
    if not records:
        return empty_res

    df = pd.DataFrame(records)
    v_col = next((c for c in ("value", "claims", "close") if c in df.columns), None)
    if "date" not in df.columns or not v_col:
        empty_res["triggers"] = ["Malformed jobless claims records."]
        empty_res["summary"] = "UNKNOWN — Malformed jobless claims data."
        return empty_res

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["claims"] = pd.to_numeric(df[v_col], errors="coerce")
    df = df.dropna(subset=["date", "claims"]).drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    df["weekly_diff"] = df["claims"].diff()
    df["sma_52w"] = df["claims"].rolling(window=52, min_periods=8).mean()
    df["std_52w"] = df["claims"].rolling(window=52, min_periods=8).std(ddof=1)
    df["z_score_52w"] = (df["claims"] - df["sma_52w"]) / df["std_52w"].replace(0, np.nan)
    df["claims_k"] = df["claims"] / 1000.0
    df["sma_52w_k"] = df["sma_52w"] / 1000.0

    latest = df.iloc[-1]
    latest_claims = float(latest["claims"])
    latest_k = latest_claims / 1000.0
    prior_claims = float(df.iloc[-2]["claims"]) if len(df) >= 2 else None
    wk_diff = float(latest["weekly_diff"]) if pd.notna(latest["weekly_diff"]) else 0.0
    wk_diff_k = wk_diff / 1000.0
    mean_52w = float(latest["sma_52w"]) if pd.notna(latest["sma_52w"]) else None
    std_52w = float(latest["std_52w"]) if pd.notna(latest["std_52w"]) else None
    z_52w = float(latest["z_score_52w"]) if pd.notna(latest["z_score_52w"]) else None
    four_wk_avg = float(df.tail(4)["claims"].mean()) if not df.tail(4).empty else None

    rising_streak = 0
    for diff_val in reversed(df["weekly_diff"].dropna().tolist()):
        if diff_val > 0:
            rising_streak += 1
        else:
            break

    triggers: list[str] = []
    if rising_streak >= 3:
        triggers.append(f"Rising {rising_streak} consecutive weeks (>= 3w rule)")
    if z_52w is not None and z_52w > 2.0:
        triggers.append(f"52w Z-score {z_52w:+.2f}σ (> +2.0σ threshold)")

    is_red = bool(triggers)
    snapshot = {
        "as_of": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
        "latest_claims": int(round(latest_claims)),
        "latest_claims_k": round(latest_k, 2),
        "prior_claims_k": round(prior_claims / 1000.0, 2) if prior_claims is not None else None,
        "wow_change_k": round(wk_diff_k, 2),
        "four_week_avg_k": round(four_wk_avg / 1000.0, 2) if four_wk_avg is not None else None,
        "window_min_k": round(float(df["claims"].min()) / 1000.0, 2),
        "window_max_k": round(float(df["claims"].max()) / 1000.0, 2),
        "recent_4_weeks": [
            {
                "date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
                "claims": int(round(float(r["claims"]))),
                "claims_k": round(float(r["claims"]) / 1000.0, 2),
            }
            for _, r in df.tail(4).iterrows()
        ],
    }

    return {
        "checkpoint": "CP2",
        "name": "Initial Jobless Claims",
        "status": "RED" if is_red else "GREEN",
        "passed": not is_red,
        "as_of": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
        "latest_claims": int(round(latest_claims)),
        "latest_claims_k": round(latest_k, 2),
        "weekly_change": int(round(wk_diff)),
        "weekly_change_k": round(wk_diff_k, 2),
        "rising_streak_weeks": rising_streak,
        "mean_52w_k": round(mean_52w / 1000.0, 2) if mean_52w is not None else None,
        "std_52w_k": round(std_52w / 1000.0, 2) if std_52w is not None else None,
        "z_score_52w": round(z_52w, 3) if z_52w is not None else None,
        "triggers": triggers,
        "summary": (
            f"RED (VETO) — {'; '.join(triggers)}"
            if is_red
            else f"GREEN — {latest_k:.1f}K ({wk_diff_k:+.1f}K WoW), rising streak: {rising_streak}w"
        ),
        "snapshot": snapshot,
        "series_df": df,
    }


# --- Cached Data Loaders ---
@st.cache_data(ttl=900, show_spinner="Computing S&P 500 252d YoY returns...")
def load_cached_sp500_yoy(
    start: str = "2024-01-01",
) -> tuple[pd.DataFrame, dict[str, Any], str | None]:
    periods = int(getattr(SP500_YOY_MOD, "TRADING_DAYS_PER_YEAR", 252))
    try:
        if SP500_YOY_MOD is not None and hasattr(SP500_YOY_MOD, "compute_sp500_yoy_return"):
            df = SP500_YOY_MOD.compute_sp500_yoy_return(start=start, periods=periods)
        else:
            spx_df = yf.download("^GSPC", start=start, auto_adjust=False, progress=False)
            spy_df = yf.download("SPY", start=start, auto_adjust=True, progress=False)
            df = pd.DataFrame(
                {
                    "spx_close": spx_df["Close"].squeeze(),
                    "spy_adj_close": spy_df["Close"].squeeze(),
                }
            )
            df["spx_yoy_price_return"] = df["spx_close"].pct_change(periods) * 100.0
            df["spy_yoy_total_return"] = df["spy_adj_close"].pct_change(periods) * 100.0
            df = df.dropna(how="all")

        if not isinstance(df, pd.DataFrame) or df.empty:
            return pd.DataFrame(), {}, "No ^GSPC / SPY history returned."

        df = df.copy()
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[~df.index.isna()].sort_index()

        valid = df.dropna(subset=["spx_yoy_price_return", "spy_yoy_total_return"])
        if valid.empty:
            return df, {}, "Insufficient history to compute 252-day YoY returns."

        latest = valid.iloc[-1]
        spx_yoy = float(latest["spx_yoy_price_return"])
        spy_yoy = float(latest["spy_yoy_total_return"])
        prev_spx_yoy = (
            float(valid["spx_yoy_price_return"].iloc[-2]) if len(valid) >= 2 else None
        )

        latest_info: dict[str, Any] = {
            "as_of": pd.Timestamp(valid.index[-1]).strftime("%Y-%m-%d"),
            "spx_close": float(latest["spx_close"]),
            "spx_yoy_price_return_pct": spx_yoy,
            "spx_yoy_delta_1d": (spx_yoy - prev_spx_yoy) if prev_spx_yoy is not None else None,
            "spy_adj_close": float(latest["spy_adj_close"]),
            "spy_yoy_total_return_pct": spy_yoy,
            "dividend_carry_spread_pct": spy_yoy - spx_yoy,
            "signal": "Positive" if (spx_yoy >= 0.0 and spy_yoy >= 0.0) else "Negative",
        }
        return df, latest_info, None
    except Exception as exc:
        return pd.DataFrame(), {}, str(exc)


def _build_multi_rsi_bundle(raw_data: dict[str, Any]) -> dict[str, Any]:
    merged_df: pd.DataFrame | None = None
    spy_rsi_by_horizon: dict[str, float | None] = {}
    meta_by_horizon: dict[str, dict[str, Any]] = {}

    for horizon, key, rsi_col in HORIZON_SPECS:
        payload = raw_data.get(key)
        if not isinstance(payload, dict) or not payload:
            continue

        spy_rsi_by_horizon[horizon] = payload.get("spy_rsi")
        meta_by_horizon[horizon] = {
            "date": payload.get("date"),
            "rsi_period": payload.get("rsi_period"),
            "spy_rsi": payload.get("spy_rsi"),
            "tickers_expected": payload.get("tickers_expected"),
            "tickers_used": payload.get("tickers_used"),
            "coverage_pct": payload.get("coverage_pct"),
            "missing": payload.get("missing", []),
            "summary": payload.get("summary", {}),
            "computed_at": payload.get("computed_at"),
        }

        rows = payload.get("rows")
        if not isinstance(rows, list) or not rows:
            continue

        hdf = pd.DataFrame(rows).copy()
        if "Ticker" not in hdf.columns:
            continue

        if rsi_col not in hdf.columns:
            alt_rsi = next((c for c in hdf.columns if str(c).lower().startswith("rsi")), None)
            if alt_rsi:
                hdf = hdf.rename(columns={alt_rsi: rsi_col})

        rename_map = {}
        if horizon != "14d":
            if "vs SPY" in hdf.columns:
                rename_map["vs SPY"] = f"vs SPY ({horizon})"
            if "Signal" in hdf.columns:
                rename_map["Signal"] = f"Signal ({horizon})"

        hdf = hdf.rename(columns=rename_map)
        expected_cols = [
            rsi_col,
            "vs SPY" if horizon == "14d" else f"vs SPY ({horizon})",
            "Signal" if horizon == "14d" else f"Signal ({horizon})",
        ]
        keep_cols = ["Ticker"] + [c for c in expected_cols if c in hdf.columns]
        hdf = hdf[keep_cols].drop_duplicates(subset=["Ticker"], keep="first")

        merged_df = hdf if merged_df is None else merged_df.merge(hdf, on="Ticker", how="outer")

    if merged_df is None:
        merged_df = pd.DataFrame()
    elif not merged_df.empty:
        constituents_df = raw_data.get("constituents_df")
        if isinstance(constituents_df, pd.DataFrame) and not constituents_df.empty:
            c_cols = [c for c in ("Ticker", "Sector") if c in constituents_df.columns]
            if len(c_cols) == 2:
                merged_df = merged_df.merge(
                    constituents_df[c_cols].drop_duplicates(subset=["Ticker"]),
                    on="Ticker",
                    how="left",
                )

    return {
        "df": merged_df,
        "spy_rsi_by_horizon": spy_rsi_by_horizon,
        "meta_by_horizon": meta_by_horizon,
    }


def _extract_spy_rsi_by_horizon(
    raw_data: dict[str, Any], fallback_spy_rsi: float | None = None
) -> dict[str, float | None]:
    bundle = raw_data.get("sp500_rsi_multi")
    bundled_map = (
        bundle.get("spy_rsi_by_horizon")
        if isinstance(bundle, dict) and isinstance(bundle.get("spy_rsi_by_horizon"), dict)
        else {}
    )
    return {
        "14d": bundled_map.get(
            "14d", (raw_data.get("sp500_rsi") or {}).get("spy_rsi", fallback_spy_rsi)
        ),
        "20d": bundled_map.get("20d", (raw_data.get("sp500_rsi_20d") or {}).get("spy_rsi")),
        "50d": bundled_map.get("50d", (raw_data.get("sp500_rsi_50d") or {}).get("spy_rsi")),
        "200d": bundled_map.get("200d", (raw_data.get("sp500_rsi_200d") or {}).get("spy_rsi")),
    }


@st.cache_data(
    ttl=getattr(config, "TTL_JSON_DATA", 3600),
    show_spinner="Loading parsed JSON & market caches...",
)
def get_cached_market_data() -> dict[str, Any]:
    market_data = load_all_market_data() if callable(load_all_market_data) else {}
    if not isinstance(market_data, dict):
        market_data = {}

    json_files = {
        "baa10y": "baa10y_data.json",
        "jobless_claims": "jobless_claims_data.json",
        "breadth_rsi_multi": "breadth_rsi_multi.json",
        "empsit": "empsit_data.json",
        "lsta_timeseries": "lsta_timeseries.json",
        "sp500_margin": "sp500_margin.json",
        "sp500_rsi": "sp500_rsi.json",
        "sp500_rsi_20d": "sp500_rsi_20d.json",
        "sp500_rsi_50d": "sp500_rsi_50d.json",
        "sp500_rsi_200d": "sp500_rsi_200d.json",
        "sp500_rsi_timeseries": "sp500_rsi_timeseries.json",
        "copper_gold_timeseries": "copper_gold_timeseries.json",
        "etf_top10_payload": "etf_top10.json",
        "bloomberg": "bloomberg_data.json",
        "vix6m": "vix6m_data.json",
        "rsi_options_by_sector": "spy_rsi_options_by_sector.json",
        "spy_options_spread": "spy_options_spread.json",
    }

    load_errors: dict[str, str] = {}
    for key, filename in json_files.items():
        if not market_data.get(key):
            fpath = _find_json_file(filename)
            if fpath is not None:
                try:
                    market_data[key] = json.loads(fpath.read_text(encoding="utf-8"))
                except Exception as exc:
                    load_errors[filename] = str(exc)

    if not market_data.get("spy_options_spread"):
        spread_payload = _load_spy_options_spread_json_fallback("spy_options_spread.json")
        if spread_payload:
            market_data["spy_options_spread"] = spread_payload

    if not market_data.get("breadth_rsi_multi"):
        legacy_fpath = _find_json_file("index_rsi_multi.json")
        if legacy_fpath is not None:
            try:
                market_data["breadth_rsi_multi"] = json.loads(
                    legacy_fpath.read_text(encoding="utf-8")
                )
            except Exception as exc:
                load_errors["index_rsi_multi.json"] = str(exc)

    if not market_data.get("index_rsi_multi") and market_data.get("breadth_rsi_multi"):
        market_data["index_rsi_multi"] = market_data["breadth_rsi_multi"]
    if not market_data.get("jobless_claims") and market_data.get("empsit"):
        market_data["jobless_claims"] = market_data["empsit"]
    if not market_data.get("breadth_rsi") and market_data.get("breadth_rsi_200d"):
        market_data["breadth_rsi"] = market_data["breadth_rsi_200d"]

    for folder in _search_directories():
        csv_path = folder / "sp500_constituents.csv"
        if csv_path.exists():
            try:
                const_df = pd.read_csv(csv_path).rename(
                    columns={"Symbol": "Ticker", "GICS Sector": "Sector"}
                )
                market_data["constituents_df"] = const_df
            except Exception as exc:
                load_errors["sp500_constituents.csv"] = str(exc)
            break

    market_data["sp500_rsi_multi"] = _build_multi_rsi_bundle(market_data)
    if load_errors:
        market_data["_load_errors"] = load_errors

    return market_data


# --- Sidebar & Verification Panels ---
def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.title("🧭 Visser Framework")
        st.caption("Macro Regime & Factor Allocation")
        st.divider()

        st.subheader("Data Pipeline")
        if st.button("🔄 Refresh & Combine Data", width="stretch"):
            with st.spinner("Running combine_data.py pipeline..."):
                try:
                    run_data_combination()
                    _clear_all_dashboard_caches()
                    _mark_refreshed()
                    st.success("Data pipeline executed and combined.csv updated successfully!")
                except Exception as exc:
                    st.error(f"Pipeline execution failed: {exc}")

        if st.button("🔄 Run Live Parsers & Refresh", width="stretch"):
            with st.spinner("Executing live python parsers and fetching fresh market data..."):
                try:
                    run_all_parsers()
                    _clear_all_dashboard_caches()
                    _mark_refreshed()
                    st.success("Live data refreshed and JSON caches updated successfully!")
                except Exception as exc:
                    st.error(f"Live parser execution failed: {exc}")

        if OPTIONS_SPREAD_MOD is not None and st.button(
            "🔄 Refresh SPY Options Spread", key="sidebar_refresh_spy_spread", width="stretch"
        ):
            target_out = _parsed_dir() / "spy_options_spread.json"
            with st.spinner("Refreshing spy_options_spread.json via options_spread.py..."):
                try:
                    if _refresh_spy_options_spread_json(target_out):
                        _clear_all_dashboard_caches()
                        _mark_refreshed()
                        st.success("Updated spy_options_spread.json!")
                    else:
                        st.error("Failed to build spy_options_spread.json.")
                except Exception as exc:
                    st.error(f"Failed to refresh SPY options spread: {exc}")

        if CP2_MOD is not None and st.button("🔄 Refresh CP2 Jobless Claims", width="stretch"):
            target_out = _parsed_dir() / "jobless_claims_data.json"
            with st.spinner("Refreshing ICSA jobless claims..."):
                try:
                    _refresh_jobless_claims_from_module(lookback_days=365, output_file=target_out)
                    _clear_all_dashboard_caches()
                    _mark_refreshed()
                    st.success("Updated jobless_claims_data.json!")
                except Exception as exc:
                    st.error(f"Failed to refresh jobless claims: {exc}")

        if st.session_state.last_refresh:
            st.caption(f"Last refreshed: {st.session_state.last_refresh}")
        render_json_freshness_bar(prefix="RSI JSON")

        st.divider()

        st.subheader("Portfolio & Risk")
        capital = st.number_input(
            "Portfolio Capital ($)",
            min_value=1000.0,
            value=100000.0,
            step=5000.0,
        )
        regime_override = st.selectbox(
            "Regime Override",
            options=["Auto (Model Driven)", "risk_on", "cautious", "elevated", "high_stress"],
            index=0,
        )

        st.divider()

        st.subheader("Runtime Logs")
        log_clicked = st.button("💾 Log Daily State & Position", width="stretch")

        return {
            "capital": capital,
            "regime_override": None if regime_override == "Auto (Model Driven)" else regime_override,
            "log_clicked": log_clicked,
        }


def render_data_verification_panel(raw_data: dict[str, Any]) -> None:
    with st.expander("🔍 Under the Hood: Data Pipeline & Range Verification", expanded=False):
        st.caption(
            "Live audit of raw Source_Data/ inputs, ETF_Tickers/ modules, Code_Modules/UI/ helpers, "
            "and Parsed_Data/ JSON caches."
        )
        render_json_freshness_bar()

        if raw_data.get("_load_errors"):
            st.error(f"File parse errors detected: {raw_data['_load_errors']}")

        audit_rows: list[dict[str, Any]] = []

        spread_payload = raw_data.get("spy_options_spread")
        if isinstance(spread_payload, dict) and spread_payload:
            spy_entry = spread_payload.get("spy") if isinstance(spread_payload.get("spy"), dict) else {}
            s_sum = spy_entry.get("summary") if isinstance(spy_entry.get("summary"), dict) else {}
            by_tkr = spread_payload.get("by_ticker") if isinstance(spread_payload.get("by_ticker"), dict) else {}
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: SPY Options Spread & Vol",
                    "File Name": "spy_options_spread.json (options_spread.py)",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(by_tkr) or 1} ticker(s)",
                    "Date Range / Latest": (
                        f"As of {spy_entry.get('as_of_date') or spread_payload.get('date', '—')} | "
                        f"Exp: {spy_entry.get('expiration', '—')} ({spy_entry.get('dte', '—')}d) | "
                        f"Spread: {s_sum.get('avg_atm_spread_pct', '—')}% | "
                        f"Verdict: {spy_entry.get('verdict', '—')}"
                    ),
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: SPY Options Spread & Vol",
                    "File Name": "spy_options_spread.json (options_spread.py)",
                    "Status": "⚠️ Empty / Not Loaded",
                    "Records / Size": "0 tickers",
                    "Date Range / Latest": "—",
                }
            )

        etf_mods = _discover_etf_modules()
        etf_as_of = st.session_state.get("etf_breadth_as_of_date") or datetime.now().strftime("%Y-%m-%d")
        audit_rows.append(
            {
                "Layer / Dataset": "Modular: Per-ETF RSI Modules",
                "File Name": f"{_etf_tickers_dir().name}/*.py + Code_Modules/UI/etf_breadth_loader.py",
                "Status": "✅ Active" if etf_mods else "⚠️ None Found",
                "Records / Size": f"{len(etf_mods)} ETF modules",
                "Date Range / Latest": (
                    f"As of {etf_as_of} | "
                    + (", ".join(m.upper() for m in etf_mods) if etf_mods else "—")
                ),
            }
        )

        opt_payload = raw_data.get("rsi_options_by_sector")
        if isinstance(opt_payload, dict) and opt_payload:
            opt_sum = opt_payload.get("summary") or {}
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: RSI Options Chains by Sector",
                    "File Name": "spy_rsi_options_by_sector.json",
                    "Status": "✅ Active",
                    "Records / Size": (
                        f"{opt_sum.get('row_count', 0)} rows | "
                        f"{opt_sum.get('unique_tickers', 0)} tkrs | "
                        f"{opt_sum.get('unique_sectors', 0)} sectors"
                    ),
                    "Date Range / Latest": (
                        f"As of {opt_payload.get('as_of', '—')} | "
                        f"OS: {opt_sum.get('oversold_rows', 0)}, "
                        f"OB: {opt_sum.get('overbought_rows', 0)}"
                    ),
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: RSI Options Chains by Sector",
                    "File Name": "spy_rsi_options_by_sector.json",
                    "Status": "⚠️ Empty / Not Loaded",
                    "Records / Size": "0 rows",
                    "Date Range / Latest": "—",
                }
            )

        for label, fpath in (
            ("Source: S&P 500 CSV", Source_Data.CONSTITUENTS),
            ("Source: LSTA PDF", Source_Data.LSTA_PDF),
        ):
            exists = fpath.exists()
            audit_rows.append(
                {
                    "Layer / Dataset": label,
                    "File Name": fpath.name,
                    "Status": "✅ Found" if exists else "❌ Missing",
                    "Records / Size": f"{fpath.stat().st_size / 1024:.1f} KB" if exists else "—",
                    "Date Range / Latest": "Raw Input File",
                }
            )

        yoy_df, yoy_info, yoy_err = load_cached_sp500_yoy(start="2024-01-01")
        if not yoy_df.empty and yoy_info and not yoy_err:
            y_valid = yoy_df.dropna(subset=["spx_yoy_price_return", "spy_yoy_total_return"])
            start_dt = y_valid.index[0].strftime("%Y-%m-%d") if not y_valid.empty else "—"
            audit_rows.append(
                {
                    "Layer / Dataset": "Live: S&P 500 252d YoY (Gate 0)",
                    "File Name": "sp500_yoy_return.py (^GSPC / SPY)",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(y_valid)} YoY pts",
                    "Date Range / Latest": (
                        f"{start_dt} → {yoy_info['as_of']} "
                        f"(^GSPC YoY: {yoy_info['spx_yoy_price_return_pct']:+.2f}%, "
                        f"SPY Total YoY: {yoy_info['spy_yoy_total_return_pct']:+.2f}%)"
                    ),
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Live: S&P 500 252d YoY (Gate 0)",
                    "File Name": "sp500_yoy_return.py (^GSPC / SPY)",
                    "Status": "⚠️ Unavailable",
                    "Records / Size": "0 pts",
                    "Date Range / Latest": yoy_err or "—",
                }
            )

        dxy_df, dxy_err = load_cached_dxy_20dma(lookback_days=90)
        if not dxy_df.empty and not dxy_err:
            d_valid = dxy_df.dropna(subset=["close", "sma_20"])
            audit_rows.append(
                {
                    "Layer / Dataset": "Live: DXY 20d MA (Gate 0)",
                    "File Name": "Charts/dxy_20dma_chart.py -> dxy_20dma.py (DX-Y.NYB)",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(d_valid)} sessions",
                    "Date Range / Latest": (
                        f"{d_valid.index[0].strftime('%Y-%m-%d')} → {d_valid.index[-1].strftime('%Y-%m-%d')} "
                        f"(Close: {d_valid['close'].iloc[-1]:.2f}, SMA20: {d_valid['sma_20'].iloc[-1]:.2f})"
                    ),
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Live: DXY 20d MA (Gate 0)",
                    "File Name": "Charts/dxy_20dma_chart.py -> dxy_20dma.py (DX-Y.NYB)",
                    "Status": "⚠️ Unavailable",
                    "Records / Size": "0 sessions",
                    "Date Range / Latest": dxy_err or "—",
                }
            )

        cg_df, cg_meta, cg_path = load_copper_gold_timeseries(raw_data)
        if not cg_df.empty and "ratio" in cg_df.columns:
            cg_valid = cg_df.dropna(subset=["ratio"])
            latest_ratio = float(cg_valid["ratio"].iloc[-1])
            latest_sma20 = (
                float(cg_valid["sma_20"].dropna().iloc[-1])
                if "sma_20" in cg_valid.columns and not cg_valid["sma_20"].dropna().empty
                else None
            )
            sma_str = f"{latest_sma20:.4f}" if latest_sma20 is not None else "—"
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: Copper/Gold Timeseries (Gate 0)",
                    "File Name": cg_path.name if cg_path else "copper_gold_timeseries.json",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(cg_valid)} dates",
                    "Date Range / Latest": (
                        f"{cg_valid.index[0].strftime('%Y-%m-%d')} → {cg_valid.index[-1].strftime('%Y-%m-%d')} "
                        f"(Ratio: {latest_ratio:.4f}, SMA20: {sma_str}, AsOf: {cg_meta.get('as_of', '—')})"
                    ),
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: Copper/Gold Timeseries (Gate 0)",
                    "File Name": "copper_gold_timeseries.json",
                    "Status": "⚠️ Empty / Not Loaded",
                    "Records / Size": "0 dates",
                    "Date Range / Latest": "—",
                }
            )

        idx_rsi_payload = raw_data.get("breadth_rsi_multi") or raw_data.get("index_rsi_multi")
        if isinstance(idx_rsi_payload, dict) and isinstance(idx_rsi_payload.get("horizons"), dict):
            h_keys = list(idx_rsi_payload["horizons"].keys())
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: S&P 500 Multi-Horizon RSI",
                    "File Name": "breadth_rsi_multi.json",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(h_keys)} horizons",
                    "Date Range / Latest": (
                        f"As of {idx_rsi_payload.get('as_of', '—')} "
                        f"({idx_rsi_payload.get('benchmark', '^GSPC')}: {', '.join(h_keys)})"
                    ),
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: S&P 500 Multi-Horizon RSI",
                    "File Name": "breadth_rsi_multi.json",
                    "Status": "⚠️ Empty / Not Loaded",
                    "Records / Size": "0 horizons",
                    "Date Range / Latest": "—",
                }
            )

        rsi_json_specs = [
            ("Parsed: S&P 500 RSI 14d (CP10)", "sp500_rsi", "sp500_rsi.json"),
            ("Parsed: S&P 500 RSI 20d", "sp500_rsi_20d", "sp500_rsi_20d.json"),
            ("Parsed: S&P 500 RSI 50d", "sp500_rsi_50d", "sp500_rsi_50d.json"),
            ("Parsed: S&P 500 RSI 200d", "sp500_rsi_200d", "sp500_rsi_200d.json"),
        ]
        for label, key, fname in rsi_json_specs:
            payload = raw_data.get(key)
            if not isinstance(payload, dict) or not payload:
                audit_rows.append(
                    {
                        "Layer / Dataset": label,
                        "File Name": fname,
                        "Status": "⚠️ Empty / Not Loaded",
                        "Records / Size": "0 rows",
                        "Date Range / Latest": "—",
                    }
                )
                continue

            rows = payload.get("rows") or []
            used = payload.get("tickers_used", len(rows))
            expected = payload.get("tickers_expected", used)
            cov = payload.get("coverage_pct")
            cov_str = f"{cov}%" if cov is not None else "—"
            spy_val = payload.get("spy_rsi", "—")
            as_of = payload.get("date") or (
                payload.get("computed_at", "")[:10] if payload.get("computed_at") else "—"
            )
            summary = payload.get("summary") or {}
            sig_str = ", ".join(f"{k}:{v}" for k, v in summary.items()) if summary else ""
            latest_detail = f"As of {as_of} | SPY RSI: {spy_val} | Cov: {cov_str}"
            if sig_str:
                latest_detail += f" ({sig_str})"

            audit_rows.append(
                {
                    "Layer / Dataset": label,
                    "File Name": fname,
                    "Status": "✅ Active",
                    "Records / Size": f"{len(rows)} rows ({used}/{expected} tickers)",
                    "Date Range / Latest": latest_detail,
                }
            )

        ts_payload = raw_data.get("sp500_rsi_timeseries")
        ts_recs = ts_payload.get("timeseries") if isinstance(ts_payload, dict) else None
        if isinstance(ts_recs, list) and ts_recs:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: RSI Timeseries (14d/20d/50d/200d)",
                    "File Name": "sp500_rsi_timeseries.json",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(ts_recs)} dates",
                    "Date Range / Latest": f"{ts_recs[0].get('date', '—')} → {ts_recs[-1].get('date', '—')}",
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: RSI Timeseries (14d/20d/50d/200d)",
                    "File Name": "sp500_rsi_timeseries.json",
                    "Status": "⚠️ Empty / Not Loaded",
                    "Records / Size": "0 dates",
                    "Date Range / Latest": "—",
                }
            )

        margin_payload = raw_data.get("sp500_margin")
        if isinstance(margin_payload, dict) and margin_payload:
            m_ts = margin_payload.get("timeseries") or []
            op_m = margin_payload.get("latest_operating_margin_pct")
            net_m = margin_payload.get("latest_net_margin_pct")
            loaded_c = margin_payload.get("tickers_loaded", 0)
            tot_c = margin_payload.get("ticker_count", 0)
            d_start = m_ts[0].get("date", "—") if m_ts else "—"
            d_end = margin_payload.get("as_of") or (m_ts[-1].get("date", "—") if m_ts else "—")
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: S&P Margins (CP4)",
                    "File Name": "sp500_margin.json",
                    "Status": "✅ Active",
                    "Records / Size": f"{len(m_ts)} qtrs ({loaded_c}/{tot_c} tkrs)",
                    "Date Range / Latest": f"{d_start} → {d_end} (Op: {op_m}%, Net: {net_m}%)",
                }
            )
        else:
            audit_rows.append(
                {
                    "Layer / Dataset": "Parsed: S&P Margins (CP4)",
                    "File Name": "sp500_margin.json",
                    "Status": "⚠️ Empty / Not Loaded",
                    "Records / Size": "0 qtrs",
                    "Date Range / Latest": "—",
                }
            )

        for label, key, fname, date_col, val_col in (
            ("Parsed: BAA10Y Spread (CP1)", "baa10y", "baa10y_data.json", "date", "value"),
            (
                "Parsed: Jobless Claims (CP2)",
                "jobless_claims",
                "jobless_claims_data.json",
                "date",
                "value",
            ),
            ("Parsed: LSTA Loans (CP8)", "lsta_timeseries", "lsta_timeseries.json", "date", "value"),
            ("Parsed: VIX6M Skew (CP9)", "vix6m", "vix6m_data.json", "date", "close"),
        ):
            payload = raw_data.get(key)
            if not payload:
                audit_rows.append(
                    {
                        "Layer / Dataset": label,
                        "File Name": fname,
                        "Status": "⚠️ Empty / Not Loaded",
                        "Records / Size": "0 rows",
                        "Date Range / Latest": "—",
                    }
                )
                continue

            records = (
                payload.get("timeseries")
                if isinstance(payload, dict) and payload.get("timeseries")
                else (payload.get("observations") if isinstance(payload, dict) else None)
            )
            if isinstance(records, list) and records:
                first_rec, last_rec = records[0], records[-1]
                d_start = first_rec.get(date_col) or first_rec.get("observation_date") or "—"
                d_end = last_rec.get(date_col) or last_rec.get("observation_date") or "—"
                v_end = last_rec.get(val_col) or last_rec.get("value") or ""
                range_str = (
                    f"{d_start} → {d_end}"
                    if d_start != "—"
                    else f"Latest: {payload.get('fetched_at', 'Loaded')[:10]}"
                )
                if v_end != "":
                    range_str += f" (Latest: {v_end})"
                audit_rows.append(
                    {
                        "Layer / Dataset": label,
                        "File Name": fname,
                        "Status": "✅ Active",
                        "Records / Size": f"{len(records)} rows",
                        "Date Range / Latest": range_str,
                    }
                )
            else:
                audit_rows.append(
                    {
                        "Layer / Dataset": label,
                        "File Name": fname,
                        "Status": "✅ Loaded (Summary)",
                        "Records / Size": f"{len(payload)} keys",
                        "Date Range / Latest": str(list(payload.keys())[:4]),
                    }
                )

        for label, key, fname in (
            ("Parsed: Breadth RSI 14d", "breadth_rsi_14d", "breadth_rsi_14d.json"),
            ("Parsed: Breadth RSI 20d", "breadth_rsi_20d", "breadth_rsi_20d.json"),
            ("Parsed: Breadth RSI 50d", "breadth_rsi_50d", "breadth_rsi_50d.json"),
            ("Parsed: Breadth RSI 200d (CP6)", "breadth_rsi", "breadth_rsi.json"),
        ):
            payload = raw_data.get(key)
            hist = payload.get("history", []) if isinstance(payload, dict) else []
            if hist:
                audit_rows.append(
                    {
                        "Layer / Dataset": label,
                        "File Name": fname,
                        "Status": "✅ Active",
                        "Records / Size": f"{len(hist)} days",
                        "Date Range / Latest": f"{hist[0]['date']} → {hist[-1]['date']} (Latest: {hist[-1]['rsi']})",
                    }
                )
            else:
                audit_rows.append(
                    {
                        "Layer / Dataset": label,
                        "File Name": fname,
                        "Status": "⚠️ Empty / Not Loaded",
                        "Records / Size": "0 days",
                        "Date Range / Latest": "—",
                    }
                )

        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)


# --- Gate 0 & Gate 1 Panels ---
def render_gate0_sp500_yoy() -> dict[str, Any]:
    st.markdown("#### 📊 Gate 0 — S&P 500 Trailing 252-Day YoY Price & Total Return")

    ctrl_col, btn_col = st.columns([3, 1])
    with ctrl_col:
        start_choice = st.selectbox(
            "History Start Date",
            options=["2024-01-01", "2023-01-01", "2022-01-01"],
            index=0,
            key="gate0_sp500_yoy_start",
        )
    with btn_col:
        st.write("")
        if st.button("🔄 Refresh S&P YoY", key="gate0_refresh_sp500_yoy", width="stretch"):
            load_cached_sp500_yoy.clear()
            st.rerun()

    yoy_df, latest_info, err = load_cached_sp500_yoy(start=start_choice)
    mod_name = SP500_YOY_MOD.__name__ if SP500_YOY_MOD is not None else "yfinance fallback"
    st.caption(
        f"Module: `{mod_name}` | Tickers: `^GSPC` (price) & `SPY` (dividend-adjusted) | "
        f"Window: `252` trading days | As Of: `{latest_info.get('as_of') or 'N/A'}`"
    )

    if err or yoy_df.empty or not latest_info:
        st.info(f"S&P 500 YoY return unavailable: {err or 'No data.'}")
        return latest_info

    spx_yoy = latest_info["spx_yoy_price_return_pct"]
    spy_yoy = latest_info["spy_yoy_total_return_pct"]
    d1_spx = latest_info.get("spx_yoy_delta_1d")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "^GSPC 252d Price YoY",
        f"{spx_yoy:+.2f}%",
        delta=f"{d1_spx:+.2f} pp vs prev" if d1_spx is not None else None,
    )
    c2.metric("SPY 252d Total Return YoY", f"{spy_yoy:+.2f}%")
    c3.metric("^GSPC Close", f"{latest_info['spx_close']:,.2f}")
    c4.metric("SPY Adj. Close", f"${latest_info['spy_adj_close']:,.2f}")

    plot_df = yoy_df.dropna(subset=["spx_yoy_price_return", "spy_yoy_total_return"])
    if not plot_df.empty:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["spx_yoy_price_return"],
                mode="lines",
                name="^GSPC Price YoY (%)",
                hovertemplate="%{x|%Y-%m-%d}<br>^GSPC Price YoY: %{y:+.2f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["spy_yoy_total_return"],
                mode="lines",
                name="SPY Total Return YoY (%)",
                line=dict(dash="dash"),
                hovertemplate="%{x|%Y-%m-%d}<br>SPY Total YoY: %{y:+.2f}%<extra></extra>",
            )
        )
        fig.add_hline(y=0.0, line_dash="dot", line_color="rgba(148, 163, 184, 0.7)")
        fig.update_layout(
            title="S&P 500 Trailing 252-Day YoY Return (^GSPC Price vs. SPY Total Return)",
            xaxis_title="Date",
            yaxis_title="YoY Return (%)",
            hovermode="x unified",
            height=290,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, width="stretch", key="gate0_sp500_yoy_chart")

    return latest_info


def render_gate0_panel(raw_data: dict[str, Any]) -> dict[str, Any]:
    yoy_info: dict[str, Any] = {}
    with st.expander(
        "🚦 Gate 0 — DXY 20d MA, Copper/Gold Timeseries & S&P 500 YoY",
        expanded=True,
    ):
        render_gate0_dxy_20dma(key_prefix="gate0")
        st.divider()
        render_gate0_copper_gold_timeseries(raw_data, key_prefix="gate0")
        st.divider()
        yoy_info = render_gate0_sp500_yoy()
    return yoy_info


def render_gate1_cp1_panel(raw_data: dict[str, Any]) -> dict[str, Any]:
    baa_payload = raw_data.get("baa10y") if isinstance(raw_data, dict) else {}
    cp1_res = evaluate_cp1_baa_spread_fallback(baa_payload)

    with st.expander("🛡️ Gate 1 — Macro Veto: CP1 BAA-10Y Credit Spread", expanded=True):
        top_l, top_r = st.columns([4, 1])
        with top_l:
            mod_name = CP1_MOD.__name__ if CP1_MOD is not None else "fallback evaluator"
            st.caption(
                f"Module: `{mod_name}` | Series: `BAA10Y` | As Of: `{cp1_res.get('as_of') or 'N/A'}` | "
                f"Freshness: `{cp1_res.get('freshness', 'N/A')}`"
            )
        with top_r:
            if CP1_MOD is not None and st.button(
                "🔄 Refresh BAA10Y", key="gate1_refresh_baa10y", width="stretch"
            ):
                target_out = _parsed_dir() / "baa10y_data.json"
                with st.spinner("Refreshing BAA10Y via cp1_baa_spread.py..."):
                    _refresh_baa10y_from_module(lookback_days=365, output_file=target_out)
                _clear_all_dashboard_caches()
                st.rerun()

        st.markdown(
            f"**CP1 Status:** `{cp1_res.get('status', 'UNKNOWN')}` — {cp1_res.get('summary', '')}"
        )

        latest_bps = cp1_res.get("latest_bps")
        latest_pct = cp1_res.get("latest_pct")
        d1_bps = cp1_res.get("daily_change_bps")
        streak_d = cp1_res.get("widening_streak_days", 0)
        z_90d = cp1_res.get("z_score_90d")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "BAA10Y Spread (bps)",
            f"{latest_bps:.1f} bps" if latest_bps is not None else "—",
            delta=f"{d1_bps:+.2f} bps" if d1_bps is not None else None,
            delta_color="inverse",
        )
        c2.metric(
            "BAA10Y Yield Spread (%)", f"{latest_pct:.2f}%" if latest_pct is not None else "—"
        )
        c3.metric("Widening Streak", f"{streak_d}d")
        c4.metric("90d Z-Score", f"{z_90d:+.2f}σ" if z_90d is not None else "—")

        series_df = cp1_res.get("series_df")
        if isinstance(series_df, pd.DataFrame) and not series_df.empty and "bps" in series_df.columns:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=series_df["date"],
                    y=series_df["bps"],
                    mode="lines",
                    name="BAA10Y (bps)",
                    hovertemplate="%{x|%Y-%m-%d}<br>Spread: %{y:.1f} bps<extra></extra>",
                )
            )
            if "sma_90_bps" in series_df.columns and not series_df["sma_90_bps"].dropna().empty:
                fig.add_trace(
                    go.Scatter(
                        x=series_df["date"],
                        y=series_df["sma_90_bps"],
                        mode="lines",
                        name="90d Avg (bps)",
                        line=dict(dash="dash"),
                        hovertemplate="%{x|%Y-%m-%d}<br>90d Avg: %{y:.1f} bps<extra></extra>",
                    )
                )
            fig.add_hline(y=600, line_dash="dot", line_color="rgba(220, 38, 38, 0.65)")
            fig.update_layout(
                title="Gate 1 / CP1 — BAA-10Y Spread Time Series (bps vs. 90d Avg & 600 bps Red Line)",
                xaxis_title="Date",
                yaxis_title="Basis Points (bps)",
                hovermode="x unified",
                height=290,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, width="stretch", key="gate1_cp1_baa10y_chart")

    return cp1_res


def render_gate1_cp2_panel(raw_data: dict[str, Any]) -> dict[str, Any]:
    claims_payload = (
        (raw_data.get("jobless_claims") or raw_data.get("empsit"))
        if isinstance(raw_data, dict)
        else {}
    )
    cp2_res = evaluate_cp2_jobless_claims_fallback(claims_payload)

    with st.expander("👷 Gate 1 — Macro Veto: CP2 Initial Jobless Claims (ICSA)", expanded=True):
        top_l, top_r = st.columns([4, 1])
        with top_l:
            mod_name = CP2_MOD.__name__ if CP2_MOD is not None else "fallback evaluator"
            st.caption(
                f"Module: `{mod_name}` | Series: `ICSA` | As Of: `{cp2_res.get('as_of') or 'N/A'}`"
            )
        with top_r:
            if CP2_MOD is not None and st.button(
                "🔄 Refresh Claims", key="gate1_refresh_claims", width="stretch"
            ):
                target_out = _parsed_dir() / "jobless_claims_data.json"
                with st.spinner("Refreshing ICSA via cp2_jobless_claims.py..."):
                    _refresh_jobless_claims_from_module(lookback_days=365, output_file=target_out)
                _clear_all_dashboard_caches()
                st.rerun()

        st.markdown(
            f"**CP2 Status:** `{cp2_res.get('status', 'UNKNOWN')}` — {cp2_res.get('summary', '')}"
        )

        latest_k = cp2_res.get("latest_claims_k")
        latest_raw = cp2_res.get("latest_claims")
        wow_k = cp2_res.get("weekly_change_k")
        streak_w = cp2_res.get("rising_streak_weeks", 0)
        z_52w = cp2_res.get("z_score_52w")
        snap = cp2_res.get("snapshot") or {}
        avg_4w_k = snap.get("four_week_avg_k")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Initial Claims (K)",
            f"{latest_k:.1f}K" if latest_k is not None else "—",
            delta=f"{wow_k:+.1f}K WoW" if wow_k is not None else None,
            delta_color="inverse",
            help=f"Exact seasonally adjusted count: {latest_raw:,}" if latest_raw is not None else None,
        )
        c2.metric("4-Week Avg (K)", f"{avg_4w_k:.1f}K" if avg_4w_k is not None else "—")
        c3.metric("Rising Streak", f"{streak_w}w")
        c4.metric("52w Z-Score", f"{z_52w:+.2f}σ" if z_52w is not None else "—")
        c5.metric(
            "1Y Range (K)",
            (
                f"{snap['window_min_k']:.1f}K–{snap['window_max_k']:.1f}K"
                if snap.get("window_min_k") is not None and snap.get("window_max_k") is not None
                else "—"
            ),
        )

        recent_4w = snap.get("recent_4_weeks") or []
        if recent_4w:
            st.caption("Joblessness Snapshot — Recent 4 Weekly Prints")
            st.dataframe(
                pd.DataFrame(recent_4w).rename(
                    columns={
                        "date": "Week Ending",
                        "claims": "Claims (SA)",
                        "claims_k": "Claims (K)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        series_df = cp2_res.get("series_df")
        if (
            isinstance(series_df, pd.DataFrame)
            and not series_df.empty
            and "claims_k" in series_df.columns
        ):
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=series_df["date"],
                    y=series_df["claims_k"],
                    mode="lines+markers",
                    name="Initial Claims (K)",
                    hovertemplate="%{x|%Y-%m-%d}<br>Claims: %{y:.1f}K<extra></extra>",
                )
            )
            if "sma_52w_k" in series_df.columns and not series_df["sma_52w_k"].dropna().empty:
                fig.add_trace(
                    go.Scatter(
                        x=series_df["date"],
                        y=series_df["sma_52w_k"],
                        mode="lines",
                        name="52w Avg (K)",
                        line=dict(dash="dash"),
                        hovertemplate="%{x|%Y-%m-%d}<br>52w Avg: %{y:.1f}K<extra></extra>",
                    )
                )
            fig.update_layout(
                title="Gate 1 / CP2 — Weekly Initial Jobless Claims (Thousands, SA)",
                xaxis_title="Week Ending Date",
                yaxis_title="Claims (Thousands)",
                hovermode="x unified",
                height=290,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, width="stretch", key="gate1_cp2_claims_chart")

    return cp2_res


# --- Phase 2 & Phase 3 Helpers and Sections ---
def _resolve_etf_top10(raw_data: dict[str, Any]) -> Any:
    for attr in ("ETF_TOP10", "etf_top10", "TOP10_HOLDINGS", "TOP_10_TICKERS"):
        val = getattr(config, attr, None)
        if val:
            return val
    if isinstance(raw_data, dict):
        for key in ("etf_top10", "ETF_TOP10", "top10_holdings", "etf_top10_payload"):
            if raw_data.get(key):
                return raw_data[key]
    fallback = list(getattr(config, "BUY_LIST", []) or [])
    return fallback[:10] if fallback else []


def _enrich_raw_data_for_macro_context(
    raw_data: dict[str, Any],
    yoy_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    enriched = dict(raw_data) if isinstance(raw_data, dict) else {}
    if isinstance(yoy_info, dict) and yoy_info:
        enriched["sp500_yoy"] = yoy_info

    dxy_df, _ = load_cached_dxy_20dma(lookback_days=90)
    if isinstance(dxy_df, pd.DataFrame) and not dxy_df.empty and "close" in dxy_df.columns:
        valid_dxy = dxy_df.dropna(subset=["close"])
        if not valid_dxy.empty:
            enriched["dxy_20dma"] = {
                "latest_close": float(valid_dxy["close"].iloc[-1]),
                "sma_20": (
                    float(valid_dxy["sma_20"].dropna().iloc[-1])
                    if "sma_20" in valid_dxy.columns and not valid_dxy["sma_20"].dropna().empty
                    else None
                ),
            }
    return enriched


def _normalize_weight_pct(weight: Any) -> float | None:
    if weight is None:
        return None
    try:
        w_f = float(weight)
        if not pd.notna(w_f):
            return None
        return round(w_f * 100.0 if 0.0 < w_f <= 1.0 else w_f, 2)
    except (TypeError, ValueError):
        return None


def _resolve_sector(ticker: str, *candidates: Any) -> str:
    for cand in candidates:
        if cand is not None and str(cand).strip() and str(cand).strip() != "—":
            return str(cand).strip()
    return SECTOR_FALLBACK_MAP.get(str(ticker or "").strip().upper(), "—")


def _is_anomalous_top10_weight(weight_pct: float | None) -> bool:
    if weight_pct is None or not pd.notna(weight_pct):
        return False
    w = float(weight_pct)
    return w > 35.0 or (w >= 25.0 and float(w).is_integer())


def _build_etf_weight_lookup(raw_data: dict[str, Any], etf_top10: Any) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    sources: list[Any] = []

    if isinstance(raw_data, dict):
        for key in ("etf_top10_payload", "etf_top10", "ETF_TOP10", "top10_holdings"):
            val = raw_data.get(key)
            if val:
                sources.append(val)
    if etf_top10:
        sources.append(etf_top10)

    def _register(
        ticker: Any,
        etf_sym: Any = None,
        weight: Any = None,
        sector: Any = None,
        company: Any = None,
    ) -> None:
        tkr = str(ticker or "").strip().upper()
        if not tkr:
            return
        entry = lookup.setdefault(
            tkr,
            {"etfs": [], "weights": [], "by_etf": {}, "sector": None, "company": None},
        )
        e_str = str(etf_sym or "").strip().upper()
        if e_str and e_str not in entry["etfs"]:
            entry["etfs"].append(e_str)

        w_norm = _normalize_weight_pct(weight)
        if w_norm is not None:
            entry["weights"].append(w_norm)
            if e_str:
                entry["by_etf"][e_str] = w_norm

        resolved_sec = _resolve_sector(tkr, entry["sector"], sector)
        if resolved_sec != "—":
            entry["sector"] = resolved_sec
        if company and not entry["company"]:
            entry["company"] = str(company)

    reserved_keys = {
        "rows",
        "etf_summaries",
        "unique_tickers",
        "warnings",
        "etfs_requested",
        "etfs_loaded",
    }

    for src in sources:
        if isinstance(src, dict):
            for r in src.get("rows") or []:
                if isinstance(r, dict):
                    _register(
                        ticker=r.get("ticker") or r.get("Ticker"),
                        etf_sym=r.get("etf") or r.get("ETF"),
                        weight=(
                            r.get("weight_pct")
                            if r.get("weight_pct") is not None
                            else r.get("weight")
                        ),
                        sector=r.get("sector") or r.get("Sector"),
                        company=r.get("company") or r.get("Company"),
                    )
            for k, v in src.items():
                if k in reserved_keys or not isinstance(v, list):
                    continue
                for item in v:
                    if isinstance(item, dict):
                        _register(
                            ticker=item.get("ticker") or item.get("Ticker"),
                            etf_sym=item.get("etf") or item.get("ETF") or k,
                            weight=(
                                item.get("weight_pct")
                                if item.get("weight_pct") is not None
                                else item.get("weight")
                            ),
                            sector=item.get("sector") or item.get("Sector"),
                            company=item.get("company") or item.get("Company"),
                        )
        elif isinstance(src, list):
            for item in src:
                if isinstance(item, dict):
                    _register(
                        ticker=item.get("ticker") or item.get("Ticker"),
                        etf_sym=item.get("etf") or item.get("ETF"),
                        weight=(
                            item.get("weight_pct")
                            if item.get("weight_pct") is not None
                            else item.get("weight")
                        ),
                        sector=item.get("sector") or item.get("Sector"),
                        company=item.get("company") or item.get("Company"),
                    )

    return lookup


def _extract_per_etf_weights(
    h_item: dict[str, Any],
    s_meta: dict[str, Any],
    l_info: dict[str, Any],
    etf_list: list[str],
) -> dict[str, float]:
    per_etf: dict[str, float] = {}

    for container in (
        l_info.get("by_etf"),
        s_meta.get("by_etf"),
        h_item.get("by_etf"),
        h_item.get("etf_weights"),
    ):
        if isinstance(container, dict):
            for sym, raw_w in container.items():
                e_key = str(sym or "").strip().upper()
                w_norm = _normalize_weight_pct(raw_w)
                if e_key and w_norm is not None:
                    per_etf[e_key] = w_norm

    for source_list_key in ("holdings_by_etf", "etf_breakdown", "etf_allocations"):
        for src in (h_item, s_meta):
            for sub in src.get(source_list_key) or []:
                if isinstance(sub, dict):
                    e_key = str(sub.get("etf") or sub.get("ETF") or "").strip().upper()
                    raw_w = (
                        sub.get("weight_pct")
                        if sub.get("weight_pct") is not None
                        else sub.get("weight")
                    )
                    w_norm = _normalize_weight_pct(raw_w)
                    if e_key and w_norm is not None:
                        per_etf[e_key] = w_norm

    if not per_etf and len(etf_list) == 1:
        single_w = _normalize_weight_pct(
            h_item.get("weight_pct")
            if h_item.get("weight_pct") is not None
            else (
                h_item.get("max_weight_pct")
                if h_item.get("max_weight_pct") is not None
                else s_meta.get("max_weight_pct")
            )
        )
        if single_w is not None:
            per_etf[etf_list[0]] = single_w

    return per_etf


@st.cache_data(ttl=900, show_spinner="Evaluating Phase 3 sector ETF trends & macro overlay...")
def _cached_sector_overlay(
    macro_context_json: str,
    top10_filtered_json: str,
    preloaded_news_json: str = "{}",
    refresh_token: int = 0,
) -> dict[str, Any]:
    if not callable(build_phase3_sector_overlay):
        return {}
    macro_ctx = json.loads(macro_context_json) if macro_context_json else {}
    top10_view = json.loads(top10_filtered_json) if top10_filtered_json else {}
    preloaded_news = json.loads(preloaded_news_json) if preloaded_news_json else None
    return build_phase3_sector_overlay(
        macro_context=macro_ctx,
        top10_filtered=top10_view,
        raw_data=None,
        refresh=bool(refresh_token > 0),
        preloaded_news=preloaded_news or None,
    )


def build_sector_overlay_for_view(
    macro_context: dict[str, Any] | None,
    top10_filtered: dict[str, Any] | None,
    raw_data: dict[str, Any] | None = None,
    preloaded_news: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if not callable(build_phase3_sector_overlay):
        return {}

    refresh_token = int(st.session_state.get("phase3_sector_refresh_token", 0) or 0)
    try:
        overlay = _cached_sector_overlay(
            macro_context_json=json.dumps(macro_context or {}, default=str),
            top10_filtered_json=json.dumps(top10_filtered or {}, default=str),
            preloaded_news_json=json.dumps(preloaded_news or {}, default=str),
            refresh_token=refresh_token,
        )
        if isinstance(overlay, dict) and overlay:
            return overlay
    except Exception:
        pass

    return build_phase3_sector_overlay(
        macro_context=macro_context,
        top10_filtered=top10_filtered,
        raw_data=raw_data,
        refresh=bool(refresh_token > 0),
        preloaded_news=preloaded_news,
    )


def render_phase3_sector_overlay_section(sector_overlay: dict[str, Any] | None) -> None:
    st.divider()
    hdr_l, hdr_r = st.columns([5, 1])
    with hdr_l:
        st.subheader("🧩 Phase 3 — Industry & Sector Conditions Overlay")
    with hdr_r:
        if st.button("🔄 Refresh Sector ETFs", key="phase3_refresh_sector_etfs", width="stretch"):
            _clear_all_dashboard_caches(bump_sector_token=True)
            st.rerun()

    if not callable(build_phase3_sector_overlay):
        st.info("`Code_Modules/Logic/sector_context.py` not yet found; add it to enable Phase 3.")
        return

    if not isinstance(sector_overlay, dict) or not sector_overlay.get("by_sector"):
        st.info("No sector overlay data available yet.")
        return

    counts = sector_overlay.get("stance_counts") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Sectors Evaluated",
        int(sector_overlay.get("sector_count", len(sector_overlay["by_sector"]))),
    )
    c2.metric("Tailwind Sectors", int(counts.get("Tailwind", 0)))
    c3.metric("Neutral Sectors", int(counts.get("Neutral", 0)))
    c4.metric("Headwind Sectors", int(counts.get("Headwind", 0)))

    st.caption(
        f"As Of: `{sector_overlay.get('as_of', 'N/A')}` · "
        f"Macro Regime: `{str(sector_overlay.get('macro_regime', 'N/A')).upper()}` · "
        f"Gate 1 Veto: `{'VETOED' if sector_overlay.get('gate1_vetoed') else 'CLEAR'}`"
    )

    sector_rows: list[dict[str, Any]] = []
    driver_rows: list[dict[str, Any]] = []

    for sec_name, info in sector_overlay["by_sector"].items():
        if not isinstance(info, dict):
            continue
        trend = info.get("etf_trend") if isinstance(info.get("etf_trend"), dict) else {}
        tkrs = info.get("tickers") if isinstance(info.get("tickers"), list) else []
        sector_rows.append(
            {
                "Sector": sec_name,
                "Proxy ETF": info.get("etf_proxy", "—"),
                "Sector Stance": info.get("sector_stance", "Neutral"),
                "ETF Trend": trend.get("trend_label", "—"),
                "% vs 50d SMA": trend.get("pct_vs_sma50"),
                "20d Ret (%)": trend.get("ret_20d_pct"),
                "RSI 14d": trend.get("rsi_14d"),
                "Holdings": len(tkrs),
                "Tickers": ", ".join(str(t) for t in tkrs[:8]) + ("..." if len(tkrs) > 8 else ""),
                "Industry Note": info.get("industry_note", ""),
            }
        )
        driver_rows.append(
            {
                "Sector": sec_name,
                "Proxy ETF": info.get("etf_proxy", "—"),
                "Cyclicality": info.get("cyclicality", "—"),
                "Rate Sensitivity": info.get("rate_sensitivity", "—"),
                "Credit Sensitivity": info.get("credit_sensitivity", "—"),
                "Key Margin Drivers": info.get("margin_drivers", "—"),
            }
        )

    stance_filter = st.selectbox(
        "Filter Sectors by Stance",
        options=["All Stances", "Tailwind", "Neutral", "Headwind"],
        index=0,
        key="phase3_stance_filter",
    )
    sec_df = pd.DataFrame(sector_rows)
    if stance_filter != "All Stances" and not sec_df.empty:
        sec_df = sec_df[sec_df["Sector Stance"] == stance_filter]

    if not sec_df.empty:
        st.dataframe(
            sec_df,
            width="stretch",
            hide_index=True,
            column_config={
                "% vs 50d SMA": st.column_config.NumberColumn(format="%+.2f%%"),
                "20d Ret (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "RSI 14d": st.column_config.NumberColumn(format="%.1f"),
                "Holdings": st.column_config.NumberColumn(format="%d"),
            },
        )

    if driver_rows:
        with st.expander("📐 Sector Rate & Credit Sensitivities + Margin Drivers", expanded=False):
            st.dataframe(pd.DataFrame(driver_rows), width="stretch", hide_index=True)


def render_phase2_macro_top10_section(
    raw_data: dict[str, Any],
    scores: dict[str, Any],
    signals: dict[str, Any],
    indicator_statuses: dict[str, Any],
    regime_override: str | None = None,
    yoy_info: dict[str, Any] | None = None,
    news_map: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    st.divider()
    st.subheader("🧭 Phase 2 — Macro Context, Numeric Signals & ETF Top-10 Filter")

    enriched_raw = _enrich_raw_data_for_macro_context(raw_data, yoy_info=yoy_info)
    etf_top10 = _resolve_etf_top10(enriched_raw)

    multi_bundle = enriched_raw.get("sp500_rsi_multi")
    candidates = multi_bundle.get("df") if isinstance(multi_bundle, dict) else None

    if callable(build_phase2_artifact):
        artifact = build_phase2_artifact(
            raw_data=enriched_raw,
            etf_top10=etf_top10,
            candidates=candidates,
            scores=scores,
            signals=signals,
            indicator_statuses=indicator_statuses,
            regime_override=regime_override,
        )
    elif callable(build_macro_context):
        ctx = build_macro_context(
            raw_data=enriched_raw,
            scores=scores,
            signals=signals,
            indicator_statuses=indicator_statuses,
            regime_override=regime_override,
        )
        top10_view = (
            filter_and_interpret_etf_top10(
                macro_context=ctx,
                etf_top10=etf_top10,
                candidates=candidates,
                raw_data=enriched_raw,
            )
            if callable(filter_and_interpret_etf_top10)
            else {
                "etf_top10": etf_top10 if isinstance(etf_top10, list) else [],
                "unique_tickers": etf_top10 if isinstance(etf_top10, list) else [],
                "filtered_rows": [],
                "holdings": [],
                "macro_summary": ctx.get("interpretation", ""),
            }
        )
        artifact = {"macro_context": ctx, "top10_filtered": top10_view}
    else:
        st.info("`Code_Modules/Logic/macro_context.py` not yet found; add it to enable Phase 2.")
        return {}

    ctx = artifact.get("macro_context") or {}
    top10_view = artifact.get("top10_filtered") or {}

    sector_overlay = build_sector_overlay_for_view(
        macro_context=ctx,
        top10_filtered=top10_view,
        raw_data=enriched_raw,
        preloaded_news=news_map,
    )
    artifact["sector_overlay"] = sector_overlay
    by_ticker_overlay = (
        sector_overlay.get("by_ticker")
        if isinstance(sector_overlay, dict) and isinstance(sector_overlay.get("by_ticker"), dict)
        else {}
    )
    by_sector_overlay = (
        sector_overlay.get("by_sector")
        if isinstance(sector_overlay, dict) and isinstance(sector_overlay.get("by_sector"), dict)
        else {}
    )

    st.info(ctx.get("interpretation") or "Macro context ready.")

    veto = ctx.get("gate1_veto") or {}
    cp1 = veto.get("cp1_baa_spread") or {}
    cp2 = veto.get("cp2_jobless_claims") or {}
    margins = ctx.get("profit_margins") or {}
    breadth = ctx.get("breadth_rsi") or {}

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Normalized Regime", str(ctx.get("active_regime") or "—").upper())
    m2.metric("Gate 1 Veto", "VETOED" if veto.get("vetoed") else "CLEAR")
    m3.metric(
        "CP1 BAA-10Y",
        f"{cp1['latest_bps']:.1f} bps" if cp1.get("latest_bps") is not None else "—",
    )
    m4.metric(
        "CP2 Claims",
        f"{cp2['latest_claims_k']:.1f}K" if cp2.get("latest_claims_k") is not None else "—",
    )
    m5.metric(
        "S&P Margin / Breadth RSI",
        f"{margins['latest_value']:.2f}%" if margins.get("latest_value") is not None else "—",
        delta=f"Avg RSI: {breadth['avg_rsi']:.1f}" if breadth.get("avg_rsi") is not None else None,
    )

    holdings_list = top10_view.get("holdings") or []
    if not holdings_list:
        st.info(
            "No `etf_top10` holdings provided yet. Define `ETF_TOP10` in `config.py` or pass "
            "`etf_top10` into `filter_and_interpret_etf_top10(...)`."
        )
        return artifact

    unique_tkrs = top10_view.get("unique_tickers") or []
    st.caption(
        f"Scoped to `etf_top10` ({len(unique_tkrs)} unique tickers): "
        f"`{', '.join(str(t) for t in unique_tkrs)}`"
    )

    ctrl_l, ctrl_r = st.columns([3, 2])
    with ctrl_l:
        quarantine_anomalies = st.checkbox(
            "Quarantine anomalous top-10 ETF weights (>35% or integer ≥25%)",
            value=True,
            key="phase2_quarantine_etf_weights",
        )
    with ctrl_r:
        holding_stance_filter = st.selectbox(
            "Filter Holdings by Sector Stance",
            options=["All Stances", "Tailwind", "Neutral", "Headwind"],
            index=0,
            key="phase2_holding_stance_filter",
        )

    stock_meta_map = top10_view.get("stock_metadata") or {}
    etf_lookup = _build_etf_weight_lookup(enriched_raw, etf_top10)
    rows_for_df: list[dict[str, Any]] = []
    per_etf_detail_rows: list[dict[str, Any]] = []
    hygiene_flags: list[dict[str, Any]] = []

    for h_item in holdings_list:
        if not isinstance(h_item, dict):
            continue
        tkr = str(h_item.get("ticker") or "").strip().upper()
        nr = h_item.get("numeric_readings") or {}
        s_meta = stock_meta_map.get(tkr) if isinstance(stock_meta_map, dict) else {}
        s_meta = s_meta if isinstance(s_meta, dict) else {}
        l_info = etf_lookup.get(tkr, {})

        raw_etfs = (
            h_item.get("etfs")
            or s_meta.get("etfs")
            or l_info.get("etfs")
            or ([h_item.get("etf")] if h_item.get("etf") else [])
        )
        etf_list = [str(e).strip().upper() for e in raw_etfs if str(e).strip()]
        etf_display = (
            ", ".join(etf_list[:4]) + (f" (+{len(etf_list) - 4})" if len(etf_list) > 4 else "")
            if etf_list
            else "—"
        )

        per_etf_map = _extract_per_etf_weights(h_item, s_meta, l_info, etf_list)
        clean_per_etf_map: dict[str, float] = {}
        for e_key, w_val in per_etf_map.items():
            if _is_anomalous_top10_weight(w_val):
                hygiene_flags.append(
                    {
                        "ETF": e_key,
                        "Ticker": tkr,
                        "Issue": "Anomalous weight (>35% or integer ≥25%)",
                        "Raw Weight (%)": w_val,
                    }
                )
                if not quarantine_anomalies:
                    clean_per_etf_map[e_key] = w_val
            else:
                clean_per_etf_map[e_key] = w_val

        etf_weights_display = (
            ", ".join(f"{e}: {w:.2f}%" for e, w in clean_per_etf_map.items())
            if clean_per_etf_map
            else ("Flagged" if per_etf_map and quarantine_anomalies else "—")
        )

        raw_weight = (
            h_item.get("weight_pct")
            if h_item.get("weight_pct") is not None
            else (
                h_item.get("max_weight_pct")
                if h_item.get("max_weight_pct") is not None
                else (
                    s_meta.get("max_weight_pct")
                    if s_meta.get("max_weight_pct") is not None
                    else (
                        max(per_etf_map.values())
                        if per_etf_map
                        else (max(l_info["weights"]) if l_info.get("weights") else None)
                    )
                )
            )
        )
        weight_val = _normalize_weight_pct(raw_weight)
        if _is_anomalous_top10_weight(weight_val):
            hygiene_flags.append(
                {
                    "ETF": etf_display,
                    "Ticker": tkr,
                    "Issue": "Anomalous aggregate/max weight",
                    "Raw Weight (%)": weight_val,
                }
            )
            if quarantine_anomalies:
                weight_val = None

        sector_val = _resolve_sector(
            tkr, h_item.get("sector"), s_meta.get("sector"), l_info.get("sector")
        )
        company_val = h_item.get("company") or s_meta.get("company") or l_info.get("company") or tkr

        t_sec_ctx = by_ticker_overlay.get(tkr) if isinstance(by_ticker_overlay.get(tkr), dict) else {}
        s_sec_ctx = (
            by_sector_overlay.get(sector_val)
            if isinstance(by_sector_overlay.get(sector_val), dict)
            else {}
        )
        sector_stance = t_sec_ctx.get("sector_stance") or s_sec_ctx.get("sector_stance") or "—"
        proxy_etf = t_sec_ctx.get("etf_proxy") or s_sec_ctx.get("etf_proxy") or "—"
        industry_note = t_sec_ctx.get("industry_note") or s_sec_ctx.get("industry_note") or "—"

        rows_for_df.append(
            {
                "ETF": etf_display,
                "Ticker": tkr,
                "Company": company_val,
                "Weight (%)": weight_val,
                "Weight by ETF": etf_weights_display,
                "ETF Count": len(etf_list) if etf_list else None,
                "Sector": sector_val,
                "Proxy ETF": proxy_etf,
                "Sector Stance": sector_stance,
                "Regime": nr.get("active_regime"),
                "Vetoed": nr.get("gate1_vetoed"),
                "RSI 14d": nr.get("ticker_rsi_14d"),
                "Breadth RSI Avg": nr.get("breadth_rsi_avg"),
                "Margin (%)": nr.get("sp500_margin_pct"),
                "Industry Note": industry_note,
                "Interpretation": h_item.get("interpretation"),
            }
        )

        for e_sym in etf_list or (list(per_etf_map.keys()) if per_etf_map else ["—"]):
            e_weight = clean_per_etf_map.get(e_sym)
            if e_sym != "—" and e_sym not in per_etf_map:
                hygiene_flags.append(
                    {
                        "ETF": e_sym,
                        "Ticker": tkr,
                        "Issue": "Missing weight in ETF",
                        "Raw Weight (%)": None,
                    }
                )
            per_etf_detail_rows.append(
                {
                    "ETF": e_sym,
                    "Ticker": tkr,
                    "Company": company_val,
                    "Weight in ETF (%)": e_weight,
                    "Sector": sector_val,
                    "Sector Stance": sector_stance,
                    "Regime": nr.get("active_regime"),
                    "RSI 14d": nr.get("ticker_rsi_14d"),
                }
            )

    if hygiene_flags:
        with st.expander(f"🧹 Top-10 Data Hygiene Flags ({len(hygiene_flags)})", expanded=False):
            st.dataframe(pd.DataFrame(hygiene_flags), width="stretch", hide_index=True)

    if rows_for_df:
        out_df = pd.DataFrame(rows_for_df)
        if holding_stance_filter != "All Stances" and "Sector Stance" in out_df.columns:
            out_df = out_df[out_df["Sector Stance"] == holding_stance_filter]

        st.dataframe(
            out_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Weight (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "ETF Count": st.column_config.NumberColumn(format="%d"),
                "RSI 14d": st.column_config.NumberColumn(format="%.1f"),
                "Breadth RSI Avg": st.column_config.NumberColumn(format="%.1f"),
                "Margin (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    if per_etf_detail_rows:
        with st.expander("📦 Stock Weight Within Each ETF Breakdown", expanded=False):
            st.dataframe(
                pd.DataFrame(per_etf_detail_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Weight in ETF (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "RSI 14d": st.column_config.NumberColumn(format="%.1f"),
                },
            )

    return artifact


# --- RSI, Margin & Time-Series Sections ---
def load_sp500_rsi_timeseries(
    raw_data: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], Path | None]:
    payload = raw_data.get("sp500_rsi_timeseries") if isinstance(raw_data, dict) else None
    resolved_path = _find_json_file("sp500_rsi_timeseries.json")

    if resolved_path is not None and (not isinstance(payload, dict) or not payload.get("timeseries")):
        try:
            payload = json.loads(resolved_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}

    if not isinstance(payload, dict):
        return pd.DataFrame(), {}, resolved_path

    records = payload.get("timeseries") or []
    meta = {k: v for k, v in payload.items() if k != "timeseries"}
    if not records:
        return pd.DataFrame(), meta, resolved_path

    ts_df = pd.DataFrame(records)
    if "date" not in ts_df.columns:
        return pd.DataFrame(), meta, resolved_path

    ts_df["date"] = pd.to_datetime(ts_df["date"], errors="coerce")
    ts_df = ts_df.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    ts_df = ts_df.set_index("date").sort_index()
    ts_df.index.name = "Date"

    for col in ts_df.columns:
        ts_df[col] = pd.to_numeric(ts_df[col], errors="coerce")

    return ts_df, meta, resolved_path


def _extract_breadth_rsi_multi_df(payload: dict[str, Any] | None) -> pd.DataFrame:
    if not isinstance(payload, dict):
        return pd.DataFrame()

    if BREADTH_RSI_MOD is not None and hasattr(BREADTH_RSI_MOD, "payload_to_timeseries_df"):
        try:
            df = BREADTH_RSI_MOD.payload_to_timeseries_df(payload)
            if isinstance(df, pd.DataFrame) and not df.empty:
                df = df.copy()
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df[~df.index.isna()].sort_index()
                df.index.name = "Date"
                return df
        except Exception:
            pass

    horizons_map = payload.get("horizons")
    if not isinstance(horizons_map, dict) or not horizons_map:
        return pd.DataFrame()

    series_by_h: dict[str, pd.Series] = {}
    for h_key, h_info in horizons_map.items():
        if not isinstance(h_info, dict):
            continue
        hist = h_info.get("history")
        if not isinstance(hist, list) or not hist:
            continue
        pts: dict[pd.Timestamp, float] = {}
        for row in hist:
            if not isinstance(row, dict) or not row.get("date"):
                continue
            raw_val = (
                row.get("rsi")
                if row.get("rsi") is not None
                else (
                    row.get("breadth_rsi")
                    if row.get("breadth_rsi") is not None
                    else row.get("index_rsi")
                )
            )
            if raw_val is not None:
                dt = pd.to_datetime(row["date"], errors="coerce")
                if pd.notna(dt):
                    pts[dt] = float(raw_val)
        if pts:
            series_by_h[str(h_key)] = pd.Series(pts).sort_index()

    if not series_by_h:
        return pd.DataFrame()

    df = pd.DataFrame(series_by_h).sort_index()
    df.index.name = "Date"
    return df


def _build_interactive_breadth_rsi_fig(
    ts_df: pd.DataFrame,
    selected_horizons: list[str],
    benchmark: str = "^GSPC",
    show_thresholds: bool = True,
) -> go.Figure:
    if BREADTH_RSI_MOD is not None and hasattr(BREADTH_RSI_MOD, "build_interactive_rsi_figure"):
        try:
            return BREADTH_RSI_MOD.build_interactive_rsi_figure(
                ts_df=ts_df,
                selected_horizons=selected_horizons,
                benchmark=benchmark,
                show_thresholds=show_thresholds,
            )
        except Exception:
            pass

    fig = go.Figure()
    if ts_df.empty or not selected_horizons:
        fig.update_layout(
            title=f"S&P 500 ({benchmark}) Index RSI Time Series — No Data Selected",
            xaxis_title="Date",
            yaxis_title="RSI (0–100)",
            yaxis=dict(range=[0, 100]),
            height=400,
        )
        return fig

    ordered = [h for h in HORIZONS_ORDERED if h in selected_horizons and h in ts_df.columns] + [
        h for h in selected_horizons if h in ts_df.columns and h not in HORIZONS_ORDERED
    ]
    for h in ordered:
        s = ts_df[h].dropna()
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s.values,
                mode="lines+markers",
                name=f"Index RSI {h}",
                marker=dict(size=4),
                hovertemplate=(
                    f"<b>Index RSI {h}</b><br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "RSI: %{y:.2f}<extra></extra>"
                ),
            )
        )

    if show_thresholds:
        for level, dash_style, label in (
            (70, "dash", "Overbought (70)"),
            (50, "dot", "Neutral (50)"),
            (30, "dash", "Oversold (30)"),
        ):
            fig.add_hline(
                y=level,
                line_dash=dash_style,
                line_width=1,
                opacity=0.6,
                annotation_text=label,
                annotation_position="top left",
            )

    latest_str = pd.Timestamp(ts_df.index[-1]).strftime("%Y-%m-%d")
    fig.update_layout(
        title=f"S&P 500 ({benchmark}) Index RSI Time Series — Latest: {latest_str}",
        xaxis_title="Date",
        yaxis_title="RSI (0–100)",
        yaxis=dict(range=[0, 100]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=65, b=40),
        height=420,
    )
    return fig


def render_interactive_breadth_rsi_section(
    raw_data: dict[str, Any], key_prefix: str = "sp500_index_rsi"
) -> None:
    st.divider()
    hdr_l, hdr_r = st.columns([5, 1])
    with hdr_l:
        st.subheader("📈 S&P 500 Index RSI Time Series (14d / 20d / 50d / 200d)")
    with hdr_r:
        if st.button("🔄 Refresh Index RSI", key=f"{key_prefix}_refresh_btn", width="stretch"):
            out_file = _parsed_dir() / "breadth_rsi_multi.json"
            if BREADTH_RSI_MOD is not None:
                with st.spinner("Computing S&P 500 Index RSI across 14d, 20d, 50d, and 200d..."):
                    if hasattr(BREADTH_RSI_MOD, "build_breadth_rsi_payload"):
                        BREADTH_RSI_MOD.build_breadth_rsi_payload(output_path=out_file)
                    elif hasattr(BREADTH_RSI_MOD, "build_index_rsi_payload"):
                        BREADTH_RSI_MOD.build_index_rsi_payload(output_path=out_file)
            _clear_all_dashboard_caches()
            st.rerun()

    payload = (
        raw_data.get("breadth_rsi_multi")
        if isinstance(raw_data, dict) and raw_data.get("breadth_rsi_multi")
        else (raw_data.get("index_rsi_multi") if isinstance(raw_data, dict) else None)
    )
    if not isinstance(payload, dict) or not payload.get("horizons"):
        fallback_horizons: dict[str, Any] = {}
        for h_key, r_key in (
            ("14d", "breadth_rsi_14d"),
            ("20d", "breadth_rsi_20d"),
            ("50d", "breadth_rsi_50d"),
            ("200d", "breadth_rsi"),
        ):
            item = raw_data.get(r_key) if isinstance(raw_data, dict) else None
            if isinstance(item, dict) and (
                item.get("history")
                or item.get("rsi") is not None
                or item.get("breadth_rsi") is not None
                or item.get("index_rsi") is not None
            ):
                fallback_horizons[h_key] = item
        if fallback_horizons:
            payload = {
                "as_of": next(
                    (
                        v.get("date")
                        for v in fallback_horizons.values()
                        if isinstance(v, dict) and v.get("date")
                    ),
                    None,
                ),
                "benchmark": "^GSPC",
                "scope": "sp500_index",
                "horizons": fallback_horizons,
            }

    ts_df = _extract_breadth_rsi_multi_df(payload)
    horizons_meta = (
        payload.get("horizons")
        if isinstance(payload, dict) and isinstance(payload.get("horizons"), dict)
        else {}
    )

    if ts_df.empty:
        st.info(
            "No S&P 500 Index RSI time-series data loaded yet. Click **Refresh Index RSI** "
            "above to fetch `^GSPC` and generate `Parsed_Data/breadth_rsi_multi.json`."
        )
        return

    available_horizons = [h for h in HORIZONS_ORDERED if h in ts_df.columns]
    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    with ctrl1:
        selected = st.multiselect(
            "Timeframes",
            options=available_horizons,
            default=available_horizons,
            key=f"{key_prefix}_horizons",
        )
    with ctrl2:
        max_pts = len(ts_df)
        min_window = min(15, max_pts)
        default_window = min(90, max_pts)
        window_days = st.slider(
            "Lookback Window (trading days)",
            min_value=min_window,
            max_value=max_pts,
            value=default_window,
            key=f"{key_prefix}_window",
        )
    with ctrl3:
        st.write("")
        show_lines = st.checkbox("30/50/70 Levels", value=True, key=f"{key_prefix}_levels")

    latest_date = (
        (payload.get("as_of") if isinstance(payload, dict) else None)
        or pd.Timestamp(ts_df.index[-1]).strftime("%Y-%m-%d")
    )
    benchmark = str(payload.get("benchmark") or "^GSPC") if isinstance(payload, dict) else "^GSPC"
    scope_str = (
        str(payload.get("scope") or "sp500_index") if isinstance(payload, dict) else "sp500_index"
    )
    st.caption(
        f"Benchmark: `{benchmark}` · Scope: `{scope_str}` · Most recent market date: **{latest_date}** · "
        "Source: `Parsed_Data/breadth_rsi_multi.json`"
    )

    if selected:
        metric_cols = st.columns(len(selected))
        for idx, h in enumerate(selected):
            h_info = horizons_meta.get(h, {}) if isinstance(horizons_meta.get(h), dict) else {}
            latest_val = h_info.get(
                "rsi",
                h_info.get("breadth_rsi", h_info.get("index_rsi")),
            )
            if latest_val is None and h in ts_df.columns and not ts_df[h].dropna().empty:
                latest_val = float(ts_df[h].dropna().iloc[-1])
            delta_5d = h_info.get("trend_5d")
            sig = h_info.get("signal")
            idx_close = h_info.get("index_close")
            sub_caption = (
                f"Close: {float(idx_close):,.2f}" if isinstance(idx_close, (int, float)) else None
            )
            with metric_cols[idx]:
                st.metric(
                    label=f"RSI {h}" + (f" · {sig}" if sig else ""),
                    value=f"{float(latest_val):.2f}" if isinstance(latest_val, (int, float)) else "—",
                    delta=(
                        f"{float(delta_5d):+.2f} (5d)"
                        if isinstance(delta_5d, (int, float))
                        else None
                    ),
                    help=sub_caption,
                )

    filtered_df = ts_df.tail(window_days)
    fig = _build_interactive_breadth_rsi_fig(
        ts_df=filtered_df,
        selected_horizons=selected,
        benchmark=benchmark,
        show_thresholds=show_lines,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_index_rsi_chart")


def render_sp500_profit_margins_section(
    raw_data: dict[str, Any], key_prefix: str = "sp500_margins"
) -> None:
    st.divider()
    hdr_l, hdr_r = st.columns([5, 1])
    with hdr_l:
        st.subheader("🏭 S&P 500 Profit Margins (Operating & Net Margin)")
    with hdr_r:
        if st.button("🔄 Refresh Margins", key=f"{key_prefix}_refresh_btn", width="stretch"):
            out_file = _parsed_dir() / "sp500_margin.json"
            if SP500_MARGIN_MOD is not None and hasattr(
                SP500_MARGIN_MOD, "build_sp500_margin_payload"
            ):
                cap_val = st.session_state.get(f"{key_prefix}_cap_tickers", 0)
                max_tk = int(cap_val) if isinstance(cap_val, (int, float)) and cap_val > 0 else None
                with st.spinner("Fetching S&P 500 quarterly income statements..."):
                    SP500_MARGIN_MOD.build_sp500_margin_payload(
                        max_tickers=max_tk, output_path=out_file
                    )
            _clear_all_dashboard_caches()
            st.rerun()

    margin_payload = raw_data.get("sp500_margin") if isinstance(raw_data, dict) else {}
    if not isinstance(margin_payload, dict) or not margin_payload:
        st.info(
            "No `sp500_margin.json` data loaded yet. Run `sp500_profit_margins.py` "
            "or click **Refresh Margins** above."
        )
        return

    op_latest = margin_payload.get("latest_operating_margin_pct")
    op_qoq = margin_payload.get("operating_margin_qoq_pp")
    net_latest = margin_payload.get("latest_net_margin_pct")
    net_qoq = margin_payload.get("net_margin_qoq_pp")
    loaded_cnt = margin_payload.get("tickers_loaded")
    total_cnt = margin_payload.get("ticker_count")
    as_of = margin_payload.get("as_of") or "N/A"
    t_source = margin_payload.get("ticker_source") or "N/A"

    cov_str = (
        f"{loaded_cnt}/{total_cnt}"
        if (loaded_cnt is not None and total_cnt is not None)
        else "N/A"
    )
    st.caption(
        f"As Of: **{as_of}** · Cadence: `{margin_payload.get('cadence', 'quarterly')}` · "
        f"Constituents Loaded: **{cov_str}** · Source: `{t_source}`"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Latest Operating Margin",
        f"{float(op_latest):.2f}%" if isinstance(op_latest, (int, float)) else "—",
        delta=f"{float(op_qoq):+.2f} pp QoQ" if isinstance(op_qoq, (int, float)) else None,
    )
    m2.metric(
        "Latest Net Profit Margin",
        f"{float(net_latest):.2f}%" if isinstance(net_latest, (int, float)) else "—",
        delta=f"{float(net_qoq):+.2f} pp QoQ" if isinstance(net_qoq, (int, float)) else None,
    )
    m3.metric("Constituents Loaded", cov_str)
    m4.metric("As Of Quarter Date", str(as_of))

    ts_records = margin_payload.get("timeseries")
    if isinstance(ts_records, list) and ts_records:
        m_df = pd.DataFrame(ts_records).copy()
        if "date" in m_df.columns:
            m_df["date"] = pd.to_datetime(m_df["date"], errors="coerce")
            m_df = m_df.dropna(subset=["date"]).sort_values("date")

        y_cols = [
            c
            for c in ("operating_margin_pct", "net_margin_pct")
            if c in m_df.columns and m_df[c].notna().any()
        ]
        if y_cols and not m_df.empty:
            fig = go.Figure()
            label_map = {
                "operating_margin_pct": "Operating Margin (%)",
                "net_margin_pct": "Net Profit Margin (%)",
            }
            for yc in y_cols:
                m_df[yc] = pd.to_numeric(m_df[yc], errors="coerce")
                fig.add_trace(
                    go.Scatter(
                        x=m_df["date"],
                        y=m_df[yc],
                        mode="lines+markers",
                        name=label_map.get(yc, yc),
                        hovertemplate=(
                            f"<b>{label_map.get(yc, yc)}</b><br>"
                            "Date: %{x|%Y-%m-%d}<br>"
                            "Margin: %{y:.2f}%<extra></extra>"
                        ),
                    )
                )
            fig.update_layout(
                title="S&P 500 Quarterly Aggregate Operating & Net Profit Margins (%)",
                xaxis_title="Quarter End Date",
                yaxis_title="Profit Margin (%)",
                hovermode="x unified",
                height=320,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_margins_chart")

    by_ticker = margin_payload.get("by_ticker")
    if isinstance(by_ticker, dict) and by_ticker:
        with st.expander("📋 Constituent Profit Margins Breakdown (`by_ticker`)", expanded=False):
            t_filter = (
                st.text_input("Filter Ticker", value="", key=f"{key_prefix}_ticker_filter")
                .strip()
                .upper()
            )
            rows = [
                {
                    "Ticker": sym,
                    "Status": info.get("status", "—"),
                    "Latest Quarter": info.get("latest_quarter", "—"),
                    "Latest Date": info.get("latest_date", "—"),
                    "Operating Margin (%)": info.get("latest_operating_margin_pct"),
                    "Net Margin (%)": info.get("latest_net_margin_pct"),
                }
                for sym, info in by_ticker.items()
                if isinstance(info, dict) and (not t_filter or t_filter in str(sym).upper())
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.info("No matching tickers for current filter.")

    with st.expander("⚙️ Margin Refresh Options", expanded=False):
        st.number_input(
            "Max Tickers on Refresh (0 = Full ~503 S&P 500)",
            min_value=0,
            max_value=600,
            value=int(st.session_state.get(f"{key_prefix}_cap_tickers", 0) or 0),
            step=25,
            key=f"{key_prefix}_cap_tickers",
        )


def build_python_time_series(
    raw_data: dict[str, Any], decimals: int = DEFAULT_DECIMALS
) -> dict[str, pd.DataFrame]:
    series_map: dict[str, pd.DataFrame] = {}

    vix_payload = raw_data.get("vix6m")
    if isinstance(vix_payload, dict) and vix_payload.get("observations"):
        series_map["vix6m"] = _records_to_series_df(
            vix_payload["observations"], "vix6m", "close", decimals
        )

    baa_payload = raw_data.get("baa10y")
    if isinstance(baa_payload, dict):
        baa_recs = baa_payload.get("timeseries") or baa_payload.get("observations")
        if baa_recs:
            series_map["baa10y"] = _records_to_series_df(baa_recs, "baa10y", "value", decimals)

    claims_payload = raw_data.get("jobless_claims") or raw_data.get("empsit")
    if isinstance(claims_payload, dict):
        claims_recs = claims_payload.get("timeseries") or claims_payload.get("observations")
        if claims_recs:
            series_map["jobless_claims"] = _records_to_series_df(
                claims_recs, "jobless_claims", "value", decimals
            )

    lsta_payload = raw_data.get("lsta_timeseries")
    if isinstance(lsta_payload, dict) and lsta_payload.get("observations"):
        series_map["lsta"] = _records_to_series_df(
            lsta_payload["observations"], "lsta", "value", decimals
        )

    return series_map


def render_time_series_line_charts(
    raw_data: dict[str, Any], decimals: int = DEFAULT_DECIMALS
) -> None:
    st.divider()
    st.subheader(f"📉 Time-Series Line Charts ({decimals} Decimal Places)")

    ts_map = build_python_time_series(raw_data, decimals=decimals)
    chart_specs = [
        ("vix6m", "vix6m", "CBOE VIX6M"),
        ("baa10y", "baa10y", "BAA10Y Spread"),
        ("jobless_claims", "jobless_claims", "Initial Jobless Claims (ICSA)"),
        ("lsta", "lsta", "LSTA Leveraged Loan Index"),
    ]

    cols = st.columns(2)
    for idx, (key, col_name, label) in enumerate(chart_specs):
        with cols[idx % 2]:
            df = ts_map.get(key)
            if df is None or df.empty or col_name not in df.columns:
                st.info(f"No time-series points available for **{label}**.")
                continue

            latest_dt = df.index[-1].strftime("%Y-%m-%d")
            latest_val = float(df[col_name].iloc[-1])
            st.metric(
                label=f"{label} (Latest: {latest_dt})",
                value=f"{latest_val:.{decimals}f}",
            )

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label}: %{{y:.{decimals}f}}<extra></extra>",
                )
            )
            fig.update_layout(
                title=label,
                xaxis_title="Date",
                yaxis_title=label,
                yaxis=dict(tickformat=f".{decimals}f"),
                hovermode="x unified",
                margin=dict(l=20, r=20, t=40, b=20),
                height=300,
            )
            st.plotly_chart(fig, width="stretch", key=f"ts_line_chart_{key}")


def render_multi_timeframe_constituent_rsi(raw_data: dict[str, Any]) -> None:
    st.subheader("🎯 S&P 500 Constituent RSI Across Timeframes (14d / 20d / 50d / 200d)")
    render_json_freshness_bar()

    bundle = raw_data.get("sp500_rsi_multi") or _build_multi_rsi_bundle(raw_data)
    mtf_df = bundle.get("df")
    meta_map = bundle.get("meta_by_horizon") or {}

    if not isinstance(mtf_df, pd.DataFrame) or mtf_df.empty:
        st.info(
            "No constituent RSI JSON rows loaded yet. Place `sp500_rsi.json`, "
            "`sp500_rsi_20d.json`, `sp500_rsi_50d.json`, or `sp500_rsi_200d.json` "
            "in `Parsed_Data/`, `Source_Data/`, or the project root and refresh."
        )
        return

    active_horizons = [h for h in HORIZONS_ORDERED if h in meta_map]
    if active_horizons:
        for col, h in zip(st.columns(len(active_horizons)), active_horizons):
            m = meta_map[h]
            spy_val = m.get("spy_rsi")
            cov_val = m.get("coverage_pct")
            col.metric(
                f"SPY RSI ({h})",
                f"{spy_val}" if spy_val is not None else "—",
                delta=f"Cov: {cov_val}%" if cov_val is not None else None,
            )

    f1, f2, f3 = st.columns(3)
    with f1:
        ticker_search = (
            st.text_input("Filter by Ticker", value="", key="mtf_ticker").strip().upper()
        )
    with f2:
        sector_options = ["All Sectors"] + (
            sorted(mtf_df["Sector"].dropna().unique().tolist())
            if "Sector" in mtf_df.columns
            else []
        )
        selected_sector = st.selectbox(
            "Sector", options=sector_options, index=0, key="mtf_sector"
        )
    with f3:
        signal_cols = [
            c
            for c in ("Signal", "Signal (20d)", "Signal (50d)", "Signal (200d)")
            if c in mtf_df.columns
        ]
        all_signals: set[str] = set()
        for sc in signal_cols:
            all_signals.update(mtf_df[sc].dropna().unique().tolist())
        signal_options = ["All Signals"] + sorted(all_signals)
        selected_signal = st.selectbox(
            "Signal Filter (Any Horizon)", options=signal_options, index=0, key="mtf_signal"
        )

    view_df = mtf_df.copy()
    if ticker_search and "Ticker" in view_df.columns:
        view_df = view_df[
            view_df["Ticker"].astype(str).str.upper().str.contains(ticker_search, na=False)
        ]
    if selected_sector != "All Sectors" and "Sector" in view_df.columns:
        view_df = view_df[view_df["Sector"] == selected_sector]
    if selected_signal != "All Signals" and signal_cols:
        mask = pd.Series(False, index=view_df.index)
        for sc in signal_cols:
            mask = mask | (view_df[sc] == selected_signal)
        view_df = view_df[mask]

    ordered_cols = [
        c
        for c in (
            "Ticker",
            "Sector",
            "RSI 14d",
            "vs SPY",
            "Signal",
            "RSI 20d",
            "vs SPY (20d)",
            "Signal (20d)",
            "RSI 50d",
            "vs SPY (50d)",
            "Signal (50d)",
            "RSI 200d",
            "vs SPY (200d)",
            "Signal (200d)",
        )
        if c in view_df.columns
    ]

    st.caption(f"Showing **{len(view_df)}** of **{len(mtf_df)}** constituents.")
    st.dataframe(
        view_df[ordered_cols] if ordered_cols else view_df, width="stretch", hide_index=True
    )


def render_breadth_timeframes_section(raw_data: dict[str, Any]) -> None:
    st.divider()
    st.subheader("S&P 500 Breadth RSI — Separate Timeframe Analysis (14d / 20d / 50d / 200d)")

    timeframe_map = {
        "14d": raw_data.get("breadth_rsi_14d"),
        "20d": raw_data.get("breadth_rsi_20d"),
        "50d": raw_data.get("breadth_rsi_50d"),
        "200d": raw_data.get("breadth_rsi"),
    }
    present_windows = [w for w, d in timeframe_map.items() if isinstance(d, dict) and d]
    if not present_windows:
        st.info("No breadth RSI JSON files loaded yet.")
        return

    for tf_tab, w in zip(st.tabs(present_windows), present_windows):
        with tf_tab:
            d = timeframe_map[w]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Breadth RSI", d.get("breadth_rsi", "—"), delta=f"5d: {d.get('trend_5d', '—')}"
            )
            c2.metric("Signal", d.get("signal", "—"))
            c3.metric("Advancing %", f"{d.get('advancing_pct', '—')}%")
            c4.metric("History Days", len(d.get("history", [])))

            st.caption(
                f"As of: {d.get('date')} | Period: {d.get('period')} | "
                f"Tickers Used: {d.get('tickers_used')} | Last <25: {d.get('last_below_25') or 'None'}"
            )

            hist = d.get("history", [])
            if hist:
                df_h = pd.DataFrame(hist)
                df_h["date"] = pd.to_datetime(df_h["date"])
                st.line_chart(df_h.set_index("date")["rsi"], height=240)


# --- Main Orchestrator ---
def _build_gate1_summary(
    g1_cp1_res: dict[str, Any],
    g1_cp2_res: dict[str, Any],
    yoy_info: dict[str, Any],
    margin_data: dict[str, Any] | None,
    bb_data: dict[str, Any] | None,
    indicator_statuses: dict[str, Any],
) -> dict[str, Any]:
    g1_latest_bps = g1_cp1_res.get("latest_bps") if isinstance(g1_cp1_res, dict) else None
    baa_live = (
        g1_latest_bps
        if g1_latest_bps is not None
        else (
            indicator_statuses.get("cp1", {}).get("value")
            or (bb_data.get("baa_bps", 0) if isinstance(bb_data, dict) else 0)
        )
    )

    cp2_claims_k = g1_cp2_res.get("latest_claims_k") if isinstance(g1_cp2_res, dict) else None
    cp2_status = g1_cp2_res.get("status") if isinstance(g1_cp2_res, dict) else "UNKNOWN"
    claims_live = (
        f"{cp2_claims_k:.1f}K ({cp2_status})"
        if cp2_claims_k is not None
        else (indicator_statuses.get("cp2", {}).get("value") or "Normal")
    )

    spx_yoy_val = yoy_info.get("spx_yoy_price_return_pct") if isinstance(yoy_info, dict) else None
    sp_yoy_live = (
        f"{spx_yoy_val:+.2f}% ({yoy_info.get('signal', 'Positive')})"
        if spx_yoy_val is not None
        else (indicator_statuses.get("cp3", {}).get("value") or "Positive")
    )

    net_m_val = margin_data.get("latest_net_margin_pct") if isinstance(margin_data, dict) else None
    op_m_val = (
        margin_data.get("latest_operating_margin_pct") if isinstance(margin_data, dict) else None
    )
    if isinstance(net_m_val, (int, float)) and isinstance(op_m_val, (int, float)):
        margin_live_str = f"Net {float(net_m_val):.2f}% / Op {float(op_m_val):.2f}%"
    elif isinstance(net_m_val, (int, float)):
        margin_live_str = f"Net {float(net_m_val):.2f}%"
    elif isinstance(op_m_val, (int, float)):
        margin_live_str = f"Op {float(op_m_val):.2f}%"
    else:
        margin_live_str = "Stable"

    return {
        "baas": baa_live,
        "claims": claims_live,
        "sp_yoy": sp_yoy_live,
        "margins": margin_live_str,
    }


def main() -> None:
    initialize_session_state()
    controls = render_sidebar()

    try:
        raw_data = get_cached_market_data()
    except Exception as exc:
        st.warning(
            f"Could not load automatic market data caches: {exc}. "
            "Click **Refresh & Combine Data** or live parsers in the sidebar."
        )
        raw_data = {}

    indicator_statuses = (
        config.get_all_indicator_statuses(raw_data)
        if hasattr(config, "get_all_indicator_statuses")
        else {}
    )
    scores = (
        calculate_regime_scores(raw_data, indicator_statuses)
        if callable(calculate_regime_scores)
        else {}
    )
    signals = (
        generate_trade_signals(
            scores=scores,
            data=raw_data,
            capital=controls["capital"],
            override=controls["regime_override"],
        )
        if callable(generate_trade_signals)
        else {}
    )

    st.session_state.active_regime = signals.get("regime", "risk_on")

    if controls["log_clicked"]:
        try:
            if callable(append_daily_log):
                append_daily_log(scores=scores, signals=signals, filepath=config.LOG_FILE)
            if callable(update_position_csv):
                update_position_csv(signals=signals, filepath=config.POSITION_FILE)
            st.toast("Saved snapshot to daily_log.csv and updated position.csv!", icon="✅")
        except Exception as exc:
            st.error(f"Failed to write runtime logs: {exc}")

    regime_display = (
        st.session_state.active_regime.upper() if st.session_state.active_regime else "UNKNOWN"
    )
    total_tickers = getattr(
        config,
        "TOTAL_TICKERS",
        len(getattr(config, "BUY_LIST", [])) + len(getattr(config, "AVOID_LIST", [])),
    )

    st.title("Macro Regime & Equity Factor Dashboard")
    st.markdown(
        f"**Active Regime:** `{regime_display}` | **Universe Size:** `{total_tickers} Tickers`"
    )

    yoy_info = render_gate0_panel(raw_data)
    g1_cp1_res = render_gate1_cp1_panel(raw_data)
    g1_cp2_res = render_gate1_cp2_panel(raw_data)
    render_data_verification_panel(raw_data)

    spy_rsi = (raw_data.get("sp500_rsi") or {}).get("spy_rsi")
    spy_rsi_by_horizon = _extract_spy_rsi_by_horizon(raw_data, fallback_spy_rsi=spy_rsi)
    breadth_data = raw_data.get("breadth_rsi") or raw_data.get("breadth")
    margin_data = raw_data.get("sp500_margin") or raw_data.get("margin")
    bb_data = raw_data.get("bloomberg")
    vix6m_data = raw_data.get("vix6m")
    vix_val = (
        vix6m_data.get("summary", {}).get("latest_close") if isinstance(vix6m_data, dict) else None
    )

    st.divider()

    tab_dashboard, tab_charts, tab_tree, tab_positions = st.tabs(
        [
            "📊 Overview & Signals",
            "📈 Factors & Breadth",
            "🌳 Visser Decision Tree",
            "💼 Positions & Logs",
        ]
    )

    with tab_dashboard:
        gate1_summary = _build_gate1_summary(
            g1_cp1_res=g1_cp1_res,
            g1_cp2_res=g1_cp2_res,
            yoy_info=yoy_info,
            margin_data=margin_data,
            bb_data=bb_data,
            indicator_statuses=indicator_statuses,
        )
        render_macro_signals(
            gate1=gate1_summary,
            gate2={},
            breadth_data=breadth_data,
            margin_data=margin_data,
            bb_data=bb_data,
            vix_val=vix_val,
            spy_rsi=spy_rsi,
            baa10y_data=raw_data.get("baa10y"),
            vix6m_data=vix6m_data,
            lsta_ts_data=raw_data.get("lsta_timeseries"),
            qmj_data=raw_data.get("qmj") or raw_data.get("qmj_data"),
            breadth_14d_data=raw_data.get("breadth_rsi_14d"),
            breadth_20d_data=raw_data.get("breadth_rsi_20d"),
            breadth_50d_data=raw_data.get("breadth_rsi_50d"),
            spy_rsi_by_horizon=spy_rsi_by_horizon,
        )

        phase2_artifact = render_phase2_macro_top10_section(
            raw_data=raw_data,
            scores=scores,
            signals=signals,
            indicator_statuses=indicator_statuses,
            regime_override=controls["regime_override"],
            yoy_info=yoy_info,
        )
        render_phase3_sector_overlay_section((phase2_artifact or {}).get("sector_overlay"))
        render_modular_etf_breadth_section(period="2y", key_prefix="overview_etf_breadth")
        render_spy_options_spread_section(raw_data, key_prefix="overview_spy_options_spread")
        render_rsi_options_by_sector_section(raw_data, key_prefix="overview_rsi_options_sector")
        render_interactive_breadth_rsi_section(raw_data, key_prefix="overview_sp500_index_rsi")
        render_sp500_profit_margins_section(raw_data, key_prefix="overview_sp500_margins")

        st.divider()
        render_multi_timeframe_constituent_rsi(raw_data)

    with tab_charts:
        def dummy_fetch_history(tickers, period="6mo"):
            return pd.DataFrame()

        render_all_charts(
            fetch_history_fn=dummy_fetch_history,
            breadth_data=breadth_data,
            margin_data=margin_data,
            lsta_ts_data=raw_data.get("lsta_timeseries") or raw_data.get("lsta_ts"),
            vix6m_data=vix6m_data,
            baa10y_data=raw_data.get("baa10y"),
        )
        render_time_series_line_charts(raw_data, decimals=DEFAULT_DECIMALS)
        render_modular_etf_breadth_section(period="2y", key_prefix="charts_etf_breadth")
        render_spy_options_spread_section(raw_data, key_prefix="charts_spy_options_spread")
        render_rsi_options_by_sector_section(raw_data, key_prefix="charts_rsi_options_sector")
        render_interactive_breadth_rsi_section(raw_data, key_prefix="charts_sp500_index_rsi")
        render_sp500_profit_margins_section(raw_data, key_prefix="charts_sp500_margins")
        render_breadth_timeframes_section(raw_data)

    with tab_tree:
        if callable(render_decision_tree):
            render_decision_tree(
                scores=scores,
                signals=signals,
                indicator_statuses=indicator_statuses,
                fallback_image="visser_decision_tree.png",
            )
        else:
            st.info("Decision tree module loading...")

    with tab_positions:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Current Target Positions (`position.csv`)")
            pos_file = getattr(config, "POSITION_FILE", None)
            if pos_file and Path(pos_file).exists():
                st.dataframe(pd.read_csv(pos_file), width="stretch")
            else:
                st.info(
                    "No `position.csv` found yet. Click **Log Daily State & Position** in the sidebar to generate."
                )

        with col2:
            st.subheader("Historical Regime Log (`daily_log.csv`)")
            log_file = getattr(config, "LOG_FILE", None)
            headers = getattr(config, "HEADERS", [])
            if log_file and Path(log_file).exists():
                log_df = load_log(headers, log_file) if callable(load_log) else pd.read_csv(log_file)
                st.dataframe(log_df.tail(25), width="stretch")
            else:
                st.info("No `daily_log.csv` found yet.")


if __name__ == "__main__":
    main()