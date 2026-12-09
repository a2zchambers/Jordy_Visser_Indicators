"""
dxy_20dma_chart.py — Standalone Gate 0 U.S. Dollar Index (DXY) 20-Day Moving Average Module.

Setup & Run:
  1. Ensure packages are installed:
       pip install streamlit pandas numpy plotly yfinance
  2. Place this file at `Code_Modules/UI/charts/dxy_20dma_chart.py` (or `Code_Modules/Charts/dxy_20dma_chart.py`).
     Optional thematic notes file: `Parsed_Data/dxy_why_drivers.json` or `Source_Data/dxy_why_drivers.json`.
  3. Test this module standalone with:
       streamlit run Code_Modules/UI/charts/dxy_20dma_chart.py
     Or import `render_gate0_dxy_20dma`, `load_cached_dxy_20dma`, and `load_cached_fed_funds`.

Troubleshooting:
  - "dxy_20dma.get_dxy_20dma is not available": verify `Code_Modules/Data/dxy_20dma.py` exists
    and defines `get_dxy_20dma(lookback_days=...)`, or check `yfinance` access to `DX-Y.NYB`.
  - Empty chart / no triggers: confirm `trig_df` has non-null `close` and `sma_20` rows across
    your selected lookback window.
  - Missing Fed Funds (DFF) overlay: FRED CSV may be temporarily unreachable; the module
    automatically falls back to `^IRX` (13-week T-bill) or allows toggling the overlay off.
  - Duplicate widget key error in Streamlit: pass a distinct `key_prefix` if rendering more
    than once on the same page.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

try:
    ROOT_DIR = Path(__file__).resolve().parents[3]
except IndexError:
    ROOT_DIR = Path.cwd()

CODE_MODULES_DIR = ROOT_DIR / "Code_Modules"
for candidate_dir in (ROOT_DIR, CODE_MODULES_DIR):
    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

try:
    from config import Parsed_Data, Source_Data
except ImportError:
    Parsed_Data = None
    Source_Data = None

try:
    from Code_Modules.Data.dxy_20dma import get_dxy_20dma
except ImportError:
    try:
        from dxy_20dma import get_dxy_20dma  # type: ignore[no-redef]
    except ImportError:
        get_dxy_20dma = None  # type: ignore[assignment]

DXY_STRETCH_PCT = 1.5


def _search_directories() -> list[Path]:
    """Return candidate directories for optional JSON driver files."""
    dirs: list[Path] = []
    if Parsed_Data is not None and getattr(Parsed_Data, "DIR", None):
        dirs.append(Path(Parsed_Data.DIR))
    else:
        dirs.append(ROOT_DIR / "Parsed_Data")

    if Source_Data is not None and getattr(Source_Data, "DIR", None):
        dirs.append(Path(Source_Data.DIR))
    else:
        dirs.append(ROOT_DIR / "Source_Data")

    dirs.append(ROOT_DIR)
    return dirs


@st.cache_data(ttl=900, show_spinner="Fetching DXY 20-day moving average...")
def load_cached_dxy_20dma(lookback_days: int = 90) -> tuple[pd.DataFrame, str | None]:
    """Fetch DXY 20-day SMA DataFrame via `get_dxy_20dma`, returning `(df, error_msg)`."""
    if not callable(get_dxy_20dma):
        return pd.DataFrame(), "dxy_20dma.get_dxy_20dma is not available."
    try:
        df = get_dxy_20dma(lookback_days=lookback_days)
        if not isinstance(df, pd.DataFrame) or df.empty:
            return pd.DataFrame(), "No DXY rows returned."
        return df, None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


@st.cache_data(ttl=3600, show_spinner="Fetching Federal Funds Effective Rate (DFF)...")
def load_cached_fed_funds(start: str = "2023-01-01") -> pd.Series:
    """Fetch daily Effective Federal Funds Rate (DFF) from FRED with a yfinance rate fallback."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = pd.read_csv(resp)
        date_col = "observation_date" if "observation_date" in raw.columns else raw.columns[0]
        val_col = "DFF" if "DFF" in raw.columns else raw.columns[1]
        dff_df = pd.DataFrame(
            {
                "date": pd.to_datetime(raw[date_col], errors="coerce"),
                "dff": pd.to_numeric(raw[val_col], errors="coerce"),
            }
        ).dropna()
        dff_df = dff_df[dff_df["date"] >= pd.to_datetime(start)].sort_values("date")
        dff_df = dff_df.drop_duplicates(subset=["date"], keep="last").set_index("date")
        series = dff_df["dff"].astype(float)
        if not series.empty:
            return series
    except Exception:
        pass

    try:
        irx = yf.download("^IRX", start=start, auto_adjust=False, progress=False)
        if isinstance(irx, pd.DataFrame) and not irx.empty and "Close" in irx.columns:
            s = pd.to_numeric(irx["Close"].squeeze(), errors="coerce").dropna()
            s.index = pd.to_datetime(s.index, errors="coerce")
            s = s[~s.index.isna()].sort_index()
            return s.astype(float)
    except Exception:
        pass

    return pd.Series(dtype=float, name="dff")


def load_dxy_why_drivers() -> dict[str, dict[str, str]]:
    """
    Optional user-curated thematic notes keyed by YYYY-MM-DD in Parsed_Data/dxy_why_drivers.json
    or Source_Data/dxy_why_drivers.json.
    """
    for folder in _search_directories():
        fpath = folder / "dxy_why_drivers.json"
        if fpath.exists():
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {str(k): v for k, v in data.items() if isinstance(v, dict)}
            except Exception:
                continue
    return {}


def build_dxy_why_payload(
    dt_str: str,
    trigger_label: str,
    close_val: float,
    sma20_val: float,
    spread_pct: float,
    streak_days: int,
    prior_streak_days: int,
    fed_rate: float | None,
    fed_delta_pp: float | None,
    stretch_pct: float = DXY_STRETCH_PCT,
    drivers_by_date: dict[str, dict[str, str]] | None = None,
) -> tuple[str, dict[str, str]]:
    """
    Build `(hover_why_text, pillar_dict)` combining DXY 20d SMA mechanics, Fed funds rate,
    and thematic drivers (economy, capital inflows, prior/AI trend, fear, and relative FX/rates).
    """
    day_drivers = (drivers_by_date or {}).get(dt_str, {})
    rate_str = f"DFF {fed_rate:.2f}%" if fed_rate is not None else "DFF N/A"
    if fed_delta_pp is not None and abs(fed_delta_pp) >= 0.005:
        rate_str += f" ({fed_delta_pp:+.2f} pp)"

    stretch_state = (
        f"Extended above +{abs(spread_pct):.2f}% band"
        if spread_pct > stretch_pct
        else (
            f"Extended below -{abs(spread_pct):.2f}% band"
            if spread_pct < -stretch_pct
            else f"Within ±{stretch_pct:.1f}% band ({spread_pct:+.2f}%)"
        )
    )

    pillars = {
        "Fed Rates & Differentials": day_drivers.get(
            "fed_rates",
            f"{rate_str} — watch US rate path vs. ECB/BoE/BoJ rate differentials (EUR is 57.6% of DXY).",
        ),
        "Economy & Catalysts": day_drivers.get(
            "economy",
            "Check US growth, payrolls, and inflation prints plus upcoming CPI/FOMC/data calendar.",
        ),
        "Capital Inflows": day_drivers.get(
            "capital_inflows",
            "Assess foreign/institutional flows into US equities, Treasuries, and USD cash.",
        ),
        "Prior Trend & AI Cycle": day_drivers.get(
            "prior_trend_ai",
            f"Streak: {streak_days}d current (prior side: {prior_streak_days}d); compare against AI/tech leadership & prior trend.",
        ),
        "Fear, Shocks & Stretch": day_drivers.get(
            "fear_sentiment",
            f"{stretch_state}; separate safe-haven/geopolitical/energy stress from trend momentum.",
        ),
    }

    driver_key_map = {
        "fed_rates": "Fed Rates & Differentials",
        "economy": "Economy & Catalysts",
        "capital_inflows": "Capital Inflows",
        "prior_trend_ai": "Prior Trend & AI Cycle",
        "fear_sentiment": "Fear, Shocks & Stretch",
    }
    custom_highlights = [
        f"{pillar_key.split(' ')[0]}: {day_drivers[d_key]}"
        for d_key, pillar_key in driver_key_map.items()
        if isinstance(day_drivers.get(d_key), str) and day_drivers[d_key].strip()
    ]

    if custom_highlights:
        hover_why = f"{rate_str} | " + " • ".join(custom_highlights[:2])
    else:
        hover_why = (
            f"{trigger_label}: Close {close_val:.2f} vs 20d SMA {sma20_val:.2f} "
            f"({spread_pct:+.2f}%) · {rate_str}"
        )

    return hover_why, pillars


def interpret_dxy_context(
    close_val: float,
    sma20_val: float,
    spread_pct: float,
    streak_days: int,
    fed_rate: float | None,
    trigger_label: str | None = None,
    stretch_pct: float = DXY_STRETCH_PCT,
) -> dict[str, str]:
    """
    Translate a DXY regime or specific trigger into practical macro, cross-asset, and watchpoint notes.
    """
    is_above = close_val > sma20_val
    is_extended_high = spread_pct > stretch_pct
    is_extended_low = spread_pct < -stretch_pct
    rate_note = f"Fed Funds at {fed_rate:.2f}%" if fed_rate is not None else "Fed Funds rate unquoted"

    if trigger_label:
        t_lower = trigger_label.lower()
        if "cross >" in t_lower or "crossed above" in t_lower:
            headline = f"USD Momentum Reclaiming 20d SMA ({trigger_label})"
            meaning = (
                "DXY closed back above its short-term 20-day moving average, signaling near-term dollar "
                "strength or buyers stepping back into USD-denominated assets."
            )
            cross_asset = (
                "A firmer dollar can tighten global financial conditions marginally, pressure commodities "
                "and unhedged foreign FX/equities, and test rate-sensitive or high-multiple growth."
            )
            watch_next = (
                f"Look for follow-through closes above {sma20_val:.2f} over the next 2–3 sessions rather "
                "than an immediate snapback below the 20d SMA."
            )
        elif "cross <" in t_lower or "crossed below" in t_lower:
            headline = f"USD Losing 20d SMA Support ({trigger_label})"
            meaning = (
                "DXY slipped back beneath its 20-day moving average, indicating near-term dollar momentum "
                "is softening or mean-reverting lower."
            )
            cross_asset = (
                "A softer dollar often eases global liquidity pressure, supports commodities/gold and "
                "non-US currencies, and provides breathing room for risk assets when not driven by panic."
            )
            watch_next = (
                f"Check whether DXY stays capped below {sma20_val:.2f} or quickly reclaims it as a failed breakdown."
            )
        elif "stretch >" in t_lower or "extended >" in t_lower:
            headline = f"Overextended Firm USD Above +{stretch_pct:.1f}% Band"
            meaning = (
                f"DXY is stretched more than +{stretch_pct:.1f}% above its 20d SMA ({spread_pct:+.2f}%), "
                "meaning short-term dollar upside is elevated and prone to pauses or mean reversion."
            )
            cross_asset = (
                "Stretched USD rallies often reflect hawkish repricing, strong US data, or defensive flows, "
                "but can create crowded positioning that snaps back toward the 20d SMA."
            )
            watch_next = (
                f"Watch whether price cools sideways or pulls back toward the 20d SMA ({sma20_val:.2f}) once "
                "the immediate catalyst passes."
            )
        elif "stretch <" in t_lower or "extended <" in t_lower:
            headline = f"Overextended Soft USD Below -{stretch_pct:.1f}% Band"
            meaning = (
                f"DXY is stretched more than -{stretch_pct:.1f}% below its 20d SMA ({spread_pct:+.2f}%), "
                "signaling heavy near-term dollar weakness that may be nearing tactical exhaustion."
            )
            cross_asset = (
                "Deeply negative spreads often accompany softer US yields/data or rotation into non-USD/real "
                "assets, though sharp rebounds toward the 20d SMA can occur on data surprises."
            )
            watch_next = (
                f"Monitor whether downside stretch persists or begins mean-reverting back toward {sma20_val:.2f}."
            )
        elif "long reclaim" in t_lower or "long-run reclaim" in t_lower:
            headline = "Multi-Week Soft-USD Trend Reclaimed to the Upside"
            meaning = (
                "After a prolonged stretch below the 20d SMA, DXY reclaimed the moving average—marking a "
                "potentially more meaningful regime shift than a routine crossover."
            )
            cross_asset = (
                "Requires checking whether the reclaim is backed by rising US rate differentials/yields "
                "or a risk-off bid, as trend shifts after long runs often carry stronger follow-through."
            )
            watch_next = (
                f"Confirm acceptance above {sma20_val:.2f} and check whether spread expands toward +{stretch_pct:.1f}%."
            )
        elif "long break" in t_lower or "long-run breakdown" in t_lower:
            headline = "Multi-Week Firm-USD Trend Broken to the Downside"
            meaning = (
                "After an extended run above the 20d SMA, DXY broke below it—signaling a notable loss of "
                "upside dollar traction."
            )
            cross_asset = (
                "Often coincides with cooling rate expectations, narrowing rate spreads, or shifting capital "
                "flows; confirm whether equities/risk assets treat it as supportive liquidity."
            )
            watch_next = (
                f"Watch for resistance on retests of {sma20_val:.2f} and whether downside momentum builds."
            )
        elif "whipsaw" in t_lower:
            headline = "Choppy / Whipsaw Dollar Action Around 20d SMA"
            meaning = (
                "Multiple 20d SMA crossovers occurred within a 7-session window, pointing to range-bound, "
                "two-way noise rather than a clean directional trend."
            )
            cross_asset = (
                "In whipsaw regimes, single-day crossover signals carry higher false-signal risk; avoid "
                "over-reacting to isolated daily moves without broader macro confirmation."
            )
            watch_next = (
                "Wait for fewer crosses and clearer directional separation from the 20d SMA before treating "
                "the move as a sustained trend."
            )
        elif "fed shift" in t_lower or "fed funds" in t_lower:
            headline = f"Policy Rate Shift Detected ({rate_note})"
            meaning = (
                f"Effective Federal Funds moved by at least 0.05 pp ({rate_note}), an important reference "
                "point for short-end funding and policy backdrop."
            )
            cross_asset = (
                "Evaluate alongside front-end Treasury yields and foreign central bank expectations to see if "
                "rate differentials are reinforcing or diverging from DXY's 20d SMA posture."
            )
            watch_next = (
                f"Track whether DXY ({close_val:.2f}) confirms the rate move by holding above or below {sma20_val:.2f}."
            )
        else:
            headline = f"Trigger Context: {trigger_label}"
            meaning = f"DXY is at {close_val:.2f} vs. 20d SMA {sma20_val:.2f} ({spread_pct:+.2f}%)."
            cross_asset = f"Context anchored with {rate_note}; weigh against rates, growth data, and risk appetite."
            watch_next = f"Monitor follow-through relative to the 20d SMA ({sma20_val:.2f}) and ±{stretch_pct:.1f}% bands."
    else:
        side_word = "Firm / Above 20d SMA" if is_above else "Softer / Below 20d SMA"
        stretch_word = (
            f"stretched above +{stretch_pct:.1f}%"
            if is_extended_high
            else (
                f"stretched below -{stretch_pct:.1f}%"
                if is_extended_low
                else f"inside ±{stretch_pct:.1f}% band"
            )
        )
        headline = f"Current Live State: {side_word} ({streak_days}d streak · {stretch_word})"
        meaning = (
            f"DXY at {close_val:.2f} vs. 20d SMA {sma20_val:.2f} ({spread_pct:+.2f}%) with a {streak_days}-day "
            f"streak {'above' if is_above else 'below'} the average ({rate_note})."
        )
        if is_above and is_extended_high:
            cross_asset = (
                "Strong near-term USD momentum that is already stretched—supportive of USD cash/rate-differential "
                "themes, but elevated odds of near-term digestion or mean reversion."
            )
        elif is_above:
            cross_asset = (
                "Constructive near-term USD backdrop without extreme stretch; keep an eye on yields, FX rate "
                "differentials, and whether USD strength is benign growth-led or stress-led."
            )
        elif is_extended_low:
            cross_asset = (
                "Near-term USD weakness is extended below the 20d SMA—often tailwind-friendly for non-USD assets "
                "and commodities, though watch for snapbacks toward the moving average."
            )
        else:
            cross_asset = (
                "Softer near-term USD bias below the 20d SMA within normal range bounds; generally less restrictive "
                "for global liquidity and risk assets unless driven by sharp growth deterioration."
            )
        watch_next = (
            f"Key reference levels: 20d SMA at {sma20_val:.2f}, upper stretch at "
            f"{sma20_val * (1.0 + stretch_pct / 100.0):.2f}, and lower stretch at "
            f"{sma20_val * (1.0 - stretch_pct / 100.0):.2f}."
        )

    return {
        "headline": headline,
        "meaning": meaning,
        "cross_asset": cross_asset,
        "watch_next": watch_next,
    }


def compute_dxy_20dma_triggers(
    df: pd.DataFrame,
    stretch_pct: float = DXY_STRETCH_PCT,
    long_run_days: int = 10,
    fed_series: pd.Series | None = None,
    drivers_by_date: dict[str, dict[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute 8 DXY 20d SMA & rate-linked triggers plus hover/click 'Why' explanations.
    Returns `(enriched_df, events_df)` with `events_df` sorted newest-first.
    """
    out = df.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()

    close = pd.to_numeric(out["close"], errors="coerce")
    sma20 = pd.to_numeric(out["sma_20"], errors="coerce")
    pct_vs = (
        pd.to_numeric(out["pct_vs_sma_20"], errors="coerce")
        if "pct_vs_sma_20" in out.columns
        else ((close - sma20) / sma20.replace(0, np.nan)) * 100.0
    )

    out["pct_vs_sma_20_calc"] = pct_vs
    out["upper_band_20dma"] = sma20 * (1.0 + stretch_pct / 100.0)
    out["lower_band_20dma"] = sma20 * (1.0 - stretch_pct / 100.0)

    above = close > sma20
    side_group = (above != above.shift(1)).cumsum()
    streak_days = above.groupby(side_group).cumcount() + 1
    prior_streak = streak_days.shift(1).fillna(0).astype(int)

    out["streak_days"] = streak_days.astype(int)
    out["prior_streak_days"] = prior_streak

    prev_close = close.shift(1)
    prev_sma20 = sma20.shift(1)
    prev_pct = pct_vs.shift(1)

    out["trig_cross_up_20dma"] = (prev_close <= prev_sma20) & (close > sma20)
    out["trig_cross_down_20dma"] = (prev_close >= prev_sma20) & (close < sma20)
    out["trig_stretch_up"] = (prev_pct <= stretch_pct) & (pct_vs > stretch_pct)
    out["trig_stretch_down"] = (prev_pct >= -stretch_pct) & (pct_vs < -stretch_pct)
    out["trig_long_run_reclaim"] = out["trig_cross_up_20dma"] & (prior_streak >= long_run_days)
    out["trig_long_run_breakdown"] = out["trig_cross_down_20dma"] & (prior_streak >= long_run_days)

    any_cross = (out["trig_cross_up_20dma"] | out["trig_cross_down_20dma"]).astype(int)
    rolling_cross_7d = any_cross.rolling(window=7, min_periods=1).sum()
    out["trig_whipsaw_cluster"] = (any_cross == 1) & (rolling_cross_7d >= 2)

    if fed_series is not None and not fed_series.empty:
        aligned_dff = fed_series.reindex(out.index, method="ffill")
        dff_diff = aligned_dff.diff().fillna(0.0)
        dff_diff_2d = aligned_dff.diff(2).fillna(0.0)
        out["fed_funds_pct"] = aligned_dff
        out["fed_funds_delta_pp"] = dff_diff
        out["trig_fed_rate_shift"] = (dff_diff.abs() >= 0.05) | (dff_diff_2d.abs() >= 0.05)
    else:
        out["fed_funds_pct"] = np.nan
        out["fed_funds_delta_pp"] = np.nan
        out["trig_fed_rate_shift"] = False

    trigger_cols = [
        "trig_cross_up_20dma",
        "trig_cross_down_20dma",
        "trig_stretch_up",
        "trig_stretch_down",
        "trig_long_run_reclaim",
        "trig_long_run_breakdown",
        "trig_whipsaw_cluster",
        "trig_fed_rate_shift",
    ]
    out["why_text"] = ""

    rule_specs = [
        ("trig_cross_up_20dma", "Crossed Above 20d SMA", "Firm USD crossover"),
        ("trig_cross_down_20dma", "Crossed Below 20d SMA", "Soft USD crossover"),
        ("trig_stretch_up", f"Extended > +{stretch_pct:.1f}% vs 20d SMA", "Overextended firm USD"),
        ("trig_stretch_down", f"Extended < -{stretch_pct:.1f}% vs 20d SMA", "Overextended soft USD"),
        ("trig_long_run_reclaim", f"Long-Run Reclaim (≥{long_run_days}d prior)", "Major trend shift up"),
        ("trig_long_run_breakdown", f"Long-Run Breakdown (≥{long_run_days}d prior)", "Major trend shift down"),
        ("trig_whipsaw_cluster", "Whipsaw Cluster (≥2 crosses / 7d)", "Choppy / range noise"),
        ("trig_fed_rate_shift", "Fed Funds Rate Shift (≥0.05 pp)", "Policy rate repricing"),
    ]

    events: list[dict[str, Any]] = []
    for col, label, context_note in rule_specs:
        hits = out[out[col].fillna(False)]
        for dt, row in hits.iterrows():
            dt_str = pd.Timestamp(dt).strftime("%Y-%m-%d")
            c_val = float(row["close"])
            s_val = float(row["sma_20"])
            p_val = float(row["pct_vs_sma_20_calc"]) if pd.notna(row["pct_vs_sma_20_calc"]) else 0.0
            st_days = int(row["streak_days"])
            pr_days = int(row["prior_streak_days"])
            dff_val = float(row["fed_funds_pct"]) if pd.notna(row["fed_funds_pct"]) else None
            dff_chg = float(row["fed_funds_delta_pp"]) if pd.notna(row["fed_funds_delta_pp"]) else None

            hover_why, pillars = build_dxy_why_payload(
                dt_str=dt_str,
                trigger_label=label,
                close_val=c_val,
                sma20_val=s_val,
                spread_pct=p_val,
                streak_days=st_days,
                prior_streak_days=pr_days,
                fed_rate=dff_val,
                fed_delta_pp=dff_chg,
                stretch_pct=stretch_pct,
                drivers_by_date=drivers_by_date,
            )

            existing = out.loc[dt, "why_text"]
            out.loc[dt, "why_text"] = f"{existing} || {hover_why}" if existing else hover_why

            events.append(
                {
                    "Date": dt_str,
                    "Trigger": label,
                    "Why": hover_why,
                    "Close": round(c_val, 2),
                    "20d SMA": round(s_val, 2),
                    "Spread (%)": round(p_val, 2),
                    "Fed Funds (%)": round(dff_val, 2) if dff_val is not None else None,
                    "Context": context_note,
                    "Pillars": pillars,
                }
            )

    out["any_trigger"] = out[trigger_cols].fillna(False).any(axis=1)
    events_df = pd.DataFrame(events)
    if not events_df.empty:
        events_df = events_df.sort_values("Date", ascending=False).reset_index(drop=True)

    return out, events_df


def build_dxy_20dma_figure(
    trig_df: pd.DataFrame,
    long_run_days: int = 10,
    show_fed_axis: bool = True,
    stretch_pct: float = DXY_STRETCH_PCT,
) -> go.Figure:
    """Build the Plotly chart for DXY spot vs. 20d SMA, stretch bands, triggers, and DFF."""
    fig = go.Figure()

    band_df = trig_df.dropna(subset=["upper_band_20dma", "lower_band_20dma"])
    if not band_df.empty:
        fig.add_trace(
            go.Scatter(
                x=band_df.index,
                y=band_df["upper_band_20dma"],
                mode="lines",
                name=f"+{stretch_pct:.1f}% Band",
                line=dict(width=1, dash="dot", color="rgba(217, 119, 6, 0.55)"),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=band_df.index,
                y=band_df["lower_band_20dma"],
                mode="lines",
                name=f"-{stretch_pct:.1f}% Band",
                line=dict(width=1, dash="dot", color="rgba(37, 99, 235, 0.55)"),
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.10)",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=trig_df.index,
            y=trig_df["close"],
            mode="lines",
            name="DXY Close",
            line=dict(width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>DXY Close: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trig_df.index,
            y=trig_df["sma_20"],
            mode="lines",
            name="20d SMA",
            line=dict(dash="dash", width=1.6),
            hovertemplate="%{x|%Y-%m-%d}<br>20d SMA: %{y:.2f}<extra></extra>",
        )
    )

    if (
        show_fed_axis
        and "fed_funds_pct" in trig_df.columns
        and not trig_df["fed_funds_pct"].dropna().empty
    ):
        fig.add_trace(
            go.Scatter(
                x=trig_df.index,
                y=trig_df["fed_funds_pct"],
                mode="lines",
                name="Fed Funds (DFF %)",
                yaxis="y2",
                line=dict(dash="longdash", width=1.4, color="rgba(13, 148, 136, 0.85)"),
                hovertemplate="%{x|%Y-%m-%d}<br>Fed Funds (DFF): %{y:.2f}%<extra></extra>",
            )
        )

    marker_specs = [
        ("trig_cross_up_20dma", "Cross > 20d SMA", "triangle-up", 10, "#16a34a"),
        ("trig_cross_down_20dma", "Cross < 20d SMA", "triangle-down", 10, "#dc2626"),
        ("trig_stretch_up", f"Stretch > +{stretch_pct:.1f}%", "diamond", 9, "#d97706"),
        ("trig_stretch_down", f"Stretch < -{stretch_pct:.1f}%", "diamond", 9, "#2563eb"),
        ("trig_long_run_reclaim", f"Long Reclaim (≥{long_run_days}d)", "star", 12, "#15803d"),
        ("trig_long_run_breakdown", f"Long Break (≥{long_run_days}d)", "star", 12, "#b91c1c"),
        ("trig_whipsaw_cluster", "Whipsaw (≥2x / 7d)", "cross", 10, "#7c3aed"),
        ("trig_fed_rate_shift", "Fed Shift (≥0.05 pp)", "square", 9, "#0d9488"),
    ]

    for col, trace_name, symbol, size, color in marker_specs:
        sub = trig_df[trig_df[col].fillna(False)]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub.index,
                    y=sub["close"],
                    mode="markers",
                    name=trace_name,
                    marker=dict(
                        symbol=symbol,
                        size=size,
                        color=color,
                        line=dict(width=1, color="#111827"),
                    ),
                    customdata=np.stack(
                        [
                            np.full(len(sub), trace_name),
                            sub["sma_20"].to_numpy(),
                            sub["pct_vs_sma_20_calc"].to_numpy(),
                            sub["why_text"].to_numpy(),
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Date: %{x|%Y-%m-%d} | Close: %{y:.2f} vs 20d SMA: %{customdata[1]:.2f} (%{customdata[2]:+.2f}%)<br>"
                        "<b>Why:</b> %{customdata[3]}<extra></extra>"
                    ),
                )
            )

    # Keep the legend cleanly below the x-axis so multi-row legend keys never overlap the title.
    layout_kwargs: dict[str, Any] = {
        "title": dict(
            text=f"DXY vs. 20d SMA — Triggers, ±{stretch_pct:.1f}% Band & Fed Funds",
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
        ),
        "xaxis": dict(title="Date"),
        "yaxis": dict(title="DXY Level"),
        "hovermode": "closest",
        "clickmode": "event+select",
        "height": 450,
        "margin": dict(l=55, r=55, t=65, b=115),
        "legend": dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="left",
            x=0.0,
            traceorder="normal",
        ),
    }
    if show_fed_axis:
        layout_kwargs["yaxis2"] = dict(
            title="Fed Funds (%)",
            overlaying="y",
            side="right",
            showgrid=False,
        )

    fig.update_layout(**layout_kwargs)
    return fig


def render_triggers_column_guide(stretch_pct: float = DXY_STRETCH_PCT, long_run_days: int = 10) -> None:
    """Explain what the 'Why' and 'Context' columns represent inside the DXY Triggers Log."""
    st.markdown("**📖 How to Read the `Why` and `Context` Columns**")
    col_why, col_ctx = st.columns(2)

    with col_why:
        st.markdown(
            "**`Why` Column — Session & Driver Snapshot**\n"
            f"* Shows the exact **Close vs. 20d SMA**, **% spread**, and **Fed Funds (`DFF`)** reading (plus any `pp` change) on that trigger date.\n"
            "* If you add custom date notes in `dxy_why_drivers.json` (such as `fed_rates`, `economy`, `capital_inflows`, `prior_trend_ai`, or `fear_sentiment`), those highlights surface right inside `Why`."
        )

    with col_ctx:
        st.markdown(
            "**`Context` Column — Trigger Regime Tag**\n"
            f"* **`Firm / Soft USD crossover`**: A fresh close above or below the 20d SMA.\n"
            f"* **`Overextended firm / soft USD`**: Spread moved outside `±{stretch_pct:.1f}%` around the 20d SMA.\n"
            f"* **`Major trend shift up / down`**: Crossover after a streak of at least `{long_run_days}` days on the prior side.\n"
            "* **`Choppy / range noise`**: Whipsaw cluster (`≥2` crossovers within 7 sessions).\n"
            "* **`Policy rate repricing`**: Effective Fed Funds (`DFF`) shifted by `≥0.05 pp`."
        )


def render_what_this_context_means(
    latest_close: float,
    sma_20: float,
    spread_pct: float,
    streak_days: int,
    latest_dff: float | None,
    selected_event: pd.Series | None = None,
    stretch_pct: float = DXY_STRETCH_PCT,
) -> None:
    """Render a concise 'What This Context Means' card for the selected trigger or latest live state."""
    st.markdown("##### 💡 What This Context Means")

    if selected_event is not None:
        ev_close = float(selected_event["Close"]) if pd.notna(selected_event["Close"]) else latest_close
        ev_sma = float(selected_event["20d SMA"]) if pd.notna(selected_event["20d SMA"]) else sma_20
        ev_spread = float(selected_event["Spread (%)"]) if pd.notna(selected_event["Spread (%)"]) else spread_pct
        ev_dff = (
            float(selected_event["Fed Funds (%)"])
            if "Fed Funds (%)" in selected_event and pd.notna(selected_event["Fed Funds (%)"])
            else latest_dff
        )
        ev_trigger = str(selected_event.get("Trigger") or "")
        ev_date = str(selected_event.get("Date") or "")

        ctx = interpret_dxy_context(
            close_val=ev_close,
            sma20_val=ev_sma,
            spread_pct=ev_spread,
            streak_days=streak_days,
            fed_rate=ev_dff,
            trigger_label=ev_trigger,
            stretch_pct=stretch_pct,
        )
        st.caption(f"Synced to clicked trigger on **`{ev_date}`** · `{ev_trigger}`")
    else:
        ctx = interpret_dxy_context(
            close_val=latest_close,
            sma20_val=sma_20,
            spread_pct=spread_pct,
            streak_days=streak_days,
            fed_rate=latest_dff,
            trigger_label=None,
            stretch_pct=stretch_pct,
        )
        st.caption("Synced to **latest live DXY state** (click any trigger marker on the chart to inspect that event)")

    st.info(
        f"**{ctx['headline']}**\n\n"
        f"* **What It Means:** {ctx['meaning']}\n"
        f"* **Cross-Asset Read-Through:** {ctx['cross_asset']}\n"
        f"* **What to Watch Next:** {ctx['watch_next']}"
    )


def render_gate0_dxy_20dma(key_prefix: str = "gate0") -> None:
    """Render DXY spot vs. 20-day moving average with 8 triggers, stretch bands, log, and context meaning."""
    st.markdown("#### 💵 Gate 0 — U.S. Dollar Index (DXY) 20-Day Moving Average")

    ctrl1, ctrl2, ctrl3, btn_col = st.columns([2, 2, 2, 1])
    with ctrl1:
        lookback_days = st.selectbox(
            "Lookback (Calendar Days)",
            options=[90, 180, 365],
            index=1,
            key=f"{key_prefix}_dxy_lookback",
        )
    with ctrl2:
        long_run_days = st.selectbox(
            "Long-Run Streak Threshold",
            options=[5, 10, 15, 20],
            index=1,
            key=f"{key_prefix}_dxy_long_run_days",
        )
    with ctrl3:
        show_fed_axis = st.checkbox(
            "Overlay Fed Funds (DFF)",
            value=True,
            key=f"{key_prefix}_dxy_show_fed_axis",
        )
    with btn_col:
        st.write("")
        if st.button("🔄 Refresh DXY", key=f"{key_prefix}_refresh_dxy", width="stretch"):
            load_cached_dxy_20dma.clear()
            load_cached_fed_funds.clear()
            st.rerun()

    dxy_df, err = load_cached_dxy_20dma(lookback_days=lookback_days)
    if err or dxy_df.empty:
        st.info(f"DXY 20d SMA unavailable: {err or 'No data.'}")
        return

    valid_df = dxy_df.dropna(subset=["close", "sma_20"])
    if valid_df.empty:
        st.info("Not enough DXY trading sessions yet to compute the 20-day moving average.")
        return

    fed_series = load_cached_fed_funds(start="2023-01-01")
    drivers_by_date = load_dxy_why_drivers()

    trig_df, events_df = compute_dxy_20dma_triggers(
        valid_df,
        stretch_pct=DXY_STRETCH_PCT,
        long_run_days=int(long_run_days),
        fed_series=fed_series,
        drivers_by_date=drivers_by_date,
    )

    latest = trig_df.iloc[-1]
    latest_dt = trig_df.index[-1]
    prev_close = float(trig_df["close"].iloc[-2]) if len(trig_df) >= 2 else None
    latest_close = float(latest["close"])
    sma_20 = float(latest["sma_20"])
    spread_pct = float(latest["pct_vs_sma_20_calc"])
    streak_days = int(latest["streak_days"]) if "streak_days" in latest and pd.notna(latest["streak_days"]) else 0
    is_above = latest_close > sma_20
    latest_dff = float(latest["fed_funds_pct"]) if pd.notna(latest["fed_funds_pct"]) else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        f"DXY Close ({latest_dt.strftime('%Y-%m-%d')})",
        f"{latest_close:.2f}",
        delta=f"{latest_close - prev_close:+.2f}" if prev_close is not None else None,
    )
    c2.metric("DXY 20d SMA", f"{sma_20:.2f}")
    c3.metric("Spread vs. 20d SMA", f"{spread_pct:+.2f}%")
    c4.metric("20d SMA Regime", "Above (Firm USD)" if is_above else "Below (Softer USD)")
    c5.metric("Fed Funds (DFF)", f"{latest_dff:.2f}%" if latest_dff is not None else "—")

    fig = build_dxy_20dma_figure(
        trig_df=trig_df,
        long_run_days=int(long_run_days),
        show_fed_axis=show_fed_axis,
        stretch_pct=DXY_STRETCH_PCT,
    )

    chart_event = st.plotly_chart(
        fig,
        width="stretch",
        key=f"{key_prefix}_dxy_20dma_chart",
        on_select="rerun",
        selection_mode="points",
    )

    clicked_row: pd.Series | None = None
    selected_pts = getattr(getattr(chart_event, "selection", None), "points", None) or []
    if selected_pts and not events_df.empty:
        pt = selected_pts[0]
        pt_date = str(pt.get("x") or "")[:10]
        matches = events_df[events_df["Date"] == pt_date]
        if not matches.empty:
            clicked_row = matches.iloc[0]
            dff_disp = (
                f"{float(clicked_row['Fed Funds (%)']):.2f}%"
                if clicked_row["Fed Funds (%)"] is not None and pd.notna(clicked_row["Fed Funds (%)"])
                else "—"
            )
            st.markdown(f"**🔎 Clicked Signal Inspector — `{clicked_row['Date']}` · {clicked_row['Trigger']}**")
            st.caption(
                f"Close: `{clicked_row['Close']:.2f}` | 20d SMA: `{clicked_row['20d SMA']:.2f}` | "
                f"Spread: `{clicked_row['Spread (%)']:+.2f}%` | Fed Funds: `{dff_disp}` | "
                f"Context: `{clicked_row['Context']}`"
            )
            pillars = clicked_row.get("Pillars") or {}
            for p_title, p_desc in pillars.items():
                st.markdown(f"* **{p_title}:** {p_desc}")

    if not events_df.empty:
        display_events = events_df.drop(columns=["Pillars"], errors="ignore")
        with st.expander(f"🔔 DXY 20d SMA Triggers Log ({len(display_events)} events)", expanded=False):
            trigger_types = ["All Triggers"] + sorted(
                display_events["Trigger"].dropna().unique().tolist()
            )
            chosen_trigger = st.selectbox(
                "Filter Trigger Type",
                options=trigger_types,
                index=0,
                key=f"{key_prefix}_dxy_trigger_filter",
            )
            filtered_events = (
                display_events
                if chosen_trigger == "All Triggers"
                else display_events[display_events["Trigger"] == chosen_trigger]
            )
            st.dataframe(filtered_events.head(25), width="stretch", hide_index=True)
            render_triggers_column_guide(
                stretch_pct=DXY_STRETCH_PCT,
                long_run_days=int(long_run_days),
            )
    else:
        st.caption("No DXY triggers fired in the selected window.")

    render_what_this_context_means(
        latest_close=latest_close,
        sma_20=sma_20,
        spread_pct=spread_pct,
        streak_days=streak_days,
        latest_dff=latest_dff,
        selected_event=clicked_row,
        stretch_pct=DXY_STRETCH_PCT,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Gate 0 — DXY 20d MA Standalone Test", layout="wide")
    render_gate0_dxy_20dma()