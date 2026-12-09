"""
breadth_rsi_horizons.py — Interactive Streamlit Time-Series Chart & Payload Builder
for S&P 500 Index RSI (^GSPC) across 14d, 20d, 50d, and 200d horizons.

Setup:
  pip install streamlit pandas plotly numpy yfinance

How It Works:
  - Reads `Parsed_Data/breadth_rsi_multi.json` (with fallback to `index_rsi_multi.json`
    or `breadth_rsi_multi_3.json`) and validates schema, chronological ordering, and
    finite values.
  - Fetches S&P 500 (`^GSPC`) daily bars from Yahoo Finance when `force_refresh=True`,
    when the saved payload is missing/invalid, or when stale (`refresh_if_stale=True`
    and `is_payload_stale(...)` returns True).
  - Computes 14d, 20d, 50d, and 200d single-index RSI on `^GSPC` (distinct from
    constituent breadth), safely setting flat-price periods (zero gain and zero loss)
    to `50.0`, derives momentum/regime `signal` and `last_below_25`, and saves via
    atomic `.tmp` -> `os.replace` writes.

Troubleshooting:
  - Date still looks old: Click "Refresh Index RSI" or pass `force_refresh=True` to
    `load_index_rsi_payload()` / `build_index_rsi_payload()`.
  - Missing `200d` line: `200d` RSI requires ~200+ trading days of history; keep
    `DEFAULT_PERIOD = "2y"` (or `"5y"`) for a clean warmup buffer.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

try:
    from config import Parsed_Data
except ImportError:
    Parsed_Data = None  # type: ignore[assignment]

HORIZONS: tuple[int, ...] = (14, 20, 50, 200)
HORIZON_KEYS: tuple[str, ...] = tuple(f"{w}d" for w in HORIZONS)
DEFAULT_BENCHMARK = "^GSPC"
DEFAULT_PERIOD = "2y"
DEFAULT_MAX_AGE_HOURS = 18.0
METRIC_TYPE = "index_rsi"
DEFAULT_SCOPE = "sp500_index"
PRIMARY_FILENAME = "breadth_rsi_multi.json"
LEGACY_FILENAMES: tuple[str, ...] = ("index_rsi_multi.json", "breadth_rsi_multi_3.json")


def _resolve_project_root() -> Path:
    try:
        here = Path(__file__).resolve()
    except NameError:
        return Path.cwd()

    if here.parent.name in ("UI", "Data", "Logic") and here.parent.parent.name == "Code_Modules":
        return here.parent.parent.parent
    if here.parent.name == "Code_Modules":
        return here.parent.parent
    return here.parent


def _output_json_path(output_path: Path | str | None = None) -> Path:
    if output_path is not None:
        return Path(output_path)
    if Parsed_Data is not None and getattr(Parsed_Data, "DIR", None):
        return Path(Parsed_Data.DIR) / PRIMARY_FILENAME
    return _resolve_project_root() / "Parsed_Data" / PRIMARY_FILENAME


def _candidate_read_paths(primary_path: Path) -> list[Path]:
    candidates: list[Path] = [primary_path]
    for legacy_name in LEGACY_FILENAMES:
        legacy_path = primary_path.parent / legacy_name
        if legacy_path not in candidates:
            candidates.append(legacy_path)
    return candidates


def parse_horizon_days(horizon: str | int) -> int:
    """Convert a horizon label like '14d', '200d', or integer into a positive window size."""
    if isinstance(horizon, int):
        days = horizon
    else:
        cleaned = str(horizon).strip().lower().rstrip("d")
        days = int(cleaned)
    if days <= 0:
        raise ValueError(f"RSI horizon must be positive, got: {horizon!r}")
    return days


def _calc_rsi_series(closes: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling RSI over `window` trading days.
    When both average gain and average loss are 0.0 (flat prices), RSI is 50.0.
    """
    if window <= 0:
        raise ValueError(f"RSI window must be positive, got: {window}")

    s = pd.to_numeric(closes, errors="coerce").astype(float)
    delta = s.diff()

    gains = delta.clip(lower=0.0)
    losses = (-delta.clip(upper=0.0))

    avg_gain = gains.rolling(window=window, min_periods=window).mean()
    avg_loss = losses.rolling(window=window, min_periods=window).mean()

    rsi = pd.Series(np.nan, index=s.index, dtype=float)
    valid_mask = avg_gain.notna() & avg_loss.notna()

    flat_mask = valid_mask & (avg_gain == 0.0) & (avg_loss == 0.0)
    all_gains_mask = valid_mask & (avg_loss == 0.0) & (avg_gain > 0.0)
    ratio_mask = valid_mask & (avg_loss > 0.0)

    rsi.loc[flat_mask] = 50.0
    rsi.loc[all_gains_mask] = 100.0

    rs = avg_gain.loc[ratio_mask] / avg_loss.loc[ratio_mask]
    rsi.loc[ratio_mask] = 100.0 - (100.0 / (1.0 + rs))

    return rsi.clip(lower=0.0, upper=100.0).round(2)


def _derive_rsi_signal(rsi_val: float | None) -> str:
    """Classify an RSI reading into momentum/regime signal labels."""
    if rsi_val is None or not np.isfinite(float(rsi_val)):
        return "UNKNOWN"
    val = float(rsi_val)
    if val >= 70.0:
        return "OVERBOUGHT"
    if val <= 30.0:
        return "OVERSOLD"
    if val < 45.0:
        return "BEARISH_MOMENTUM"
    if val > 55.0:
        return "BULLISH_MOMENTUM"
    return "NEUTRAL"


def _parse_timestamp_utc(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        raw_str = str(value).strip()
        if not raw_str:
            return None
        try:
            if len(raw_str) == 10 and raw_str[4] == "-" and raw_str[7] == "-":
                dt = datetime.strptime(raw_str, "%Y-%m-%d").replace(
                    hour=21, minute=0, second=0, tzinfo=timezone.utc
                )
            else:
                dt = datetime.fromisoformat(raw_str.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_payload_stale(
    payload: dict[str, Any] | None,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    now_utc: datetime | None = None,
) -> tuple[bool, str]:
    """
    Determine whether `payload` is stale based on `generated_at` or `as_of`.
    Returns `(is_stale, detail_message)`.
    """
    if not isinstance(payload, dict) or not payload:
        return True, "Payload is missing or empty."

    ref_dt = _parse_timestamp_utc(payload.get("generated_at")) or _parse_timestamp_utc(
        payload.get("as_of")
    )
    if ref_dt is None:
        return True, "Payload lacks a valid `generated_at` or `as_of` timestamp."

    current = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
    age_hours = (current - ref_dt).total_seconds() / 3600.0
    if age_hours > max_age_hours:
        return (
            True,
            f"Stale ({age_hours:.1f}h old > {max_age_hours:.0f}h limit; "
            f"as_of={payload.get('as_of')}, generated_at={payload.get('generated_at')}).",
        )
    return False, f"Fresh ({age_hours:.1f}h old; as_of={payload.get('as_of')})."


def validate_index_rsi_payload(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Validate schema, chronological ordering, duplicate dates, and finite numeric
    values before writing or consuming a payload.
    """
    errors: list[str] = []
    if not isinstance(payload, dict):
        return False, ["Payload must be a JSON dictionary."]

    as_of = str(payload.get("as_of") or "").strip()
    try:
        datetime.strptime(as_of, "%Y-%m-%d")
    except ValueError:
        errors.append(f"Invalid or missing `as_of` date: {as_of!r}.")

    horizons = payload.get("horizons")
    if not isinstance(horizons, dict) or not horizons:
        errors.append("Missing or empty `horizons` object.")
        return False, errors

    for h_key, h_info in horizons.items():
        if not isinstance(h_info, dict):
            errors.append(f"Horizon {h_key!r} must be an object.")
            continue

        latest_val = h_info.get("rsi", h_info.get("index_rsi"))
        if latest_val is None or not np.isfinite(float(latest_val)):
            errors.append(f"Horizon {h_key!r} has non-finite or missing RSI value: {latest_val!r}.")

        hist = h_info.get("history")
        if not isinstance(hist, list) or not hist:
            errors.append(f"Horizon {h_key!r} has empty `history` list.")
            continue

        prev_dt: datetime | None = None
        for idx, row in enumerate(hist):
            if not isinstance(row, dict):
                errors.append(f"Horizon {h_key!r} history[{idx}] must be an object.")
                continue
            d_str = str(row.get("date") or "").strip()
            try:
                dt = datetime.strptime(d_str, "%Y-%m-%d")
            except ValueError:
                errors.append(f"Horizon {h_key!r} history[{idx}] has invalid date {d_str!r}.")
                continue

            if prev_dt is not None:
                if dt == prev_dt:
                    errors.append(f"Horizon {h_key!r} has duplicate date {d_str!r}.")
                elif dt < prev_dt:
                    errors.append(f"Horizon {h_key!r} history is out of order at {d_str!r}.")
            prev_dt = dt

            r_val = row.get("rsi", row.get("index_rsi"))
            if r_val is None or not np.isfinite(float(r_val)):
                errors.append(f"Horizon {h_key!r} history[{idx}] has non-finite RSI {r_val!r}.")

    return len(errors) == 0, errors


def _save_payload_atomic(payload: dict[str, Any], path: Path) -> Path:
    """Validate payload and write atomically via a temporary file and `os.replace`."""
    is_valid, errors = validate_index_rsi_payload(payload)
    if not is_valid:
        raise ValueError(f"Refusing to write invalid RSI payload: {'; '.join(errors)}")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}_", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def _read_saved_payload(path: Path) -> dict[str, Any] | None:
    for candidate in _candidate_read_paths(path):
        if not candidate.exists():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            data.setdefault("metric_type", METRIC_TYPE)
            data.setdefault("scope", DEFAULT_SCOPE)
            data.setdefault("is_constituent_breadth", False)
            is_valid, _ = validate_index_rsi_payload(data)
            if is_valid:
                return data
        except Exception:
            continue
    return None


def _download_index_closes(benchmark: str = DEFAULT_BENCHMARK, period: str = DEFAULT_PERIOD) -> pd.Series:
    """Fetch daily closing prices for `benchmark` from Yahoo Finance."""
    hist_df = pd.DataFrame()
    ticker = yf.Ticker(benchmark)
    hist_df = ticker.history(period=period, interval="1d", auto_adjust=True)
    if hist_df is None or hist_df.empty:
        hist_df = yf.download(
            benchmark,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )

    if hist_df is None or hist_df.empty:
        raise RuntimeError(f"No price data returned from Yahoo Finance for {benchmark} ({period}).")

    if isinstance(hist_df.columns, pd.MultiIndex):
        if "Close" in hist_df.columns.get_level_values(0):
            close_obj = hist_df["Close"]
            close_col = close_obj.iloc[:, 0] if isinstance(close_obj, pd.DataFrame) else close_obj
        else:
            close_col = pd.Series(dtype=float)
    else:
        close_col = hist_df["Close"] if "Close" in hist_df.columns else pd.Series(dtype=float)

    closes = pd.to_numeric(close_col, errors="coerce").dropna()
    closes.index = pd.to_datetime(closes.index, errors="coerce")
    closes = closes[~closes.index.isna()]
    if getattr(closes.index, "tz", None) is not None:
        closes.index = closes.index.tz_localize(None)
    closes = closes[~closes.index.duplicated(keep="last")].sort_index()

    if closes.empty:
        raise RuntimeError(f"Close series was empty after cleaning for {benchmark}.")
    return closes.astype(float)


def fetch_yfinance_sp500_rsi_payload(
    benchmark: str = DEFAULT_BENCHMARK,
    period: str = DEFAULT_PERIOD,
    save_json: bool = True,
    output_path: Path | str | None = None,
    closes: pd.Series | None = None,
) -> dict[str, Any]:
    """Fetch S&P 500 index history and build 14d/20d/50d/200d Index RSI payload."""
    warnings: list[str] = []
    target_path = _output_json_path(output_path)

    try:
        clean_closes = (
            pd.to_numeric(closes, errors="coerce").dropna().sort_index()
            if closes is not None
            else _download_index_closes(benchmark=benchmark, period=period)
        )
        clean_closes = clean_closes[~clean_closes.index.duplicated(keep="last")]
    except Exception as exc:
        return {
            "as_of": None,
            "most_recent_market_date": None,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "benchmark": benchmark,
            "scope": DEFAULT_SCOPE,
            "metric_type": METRIC_TYPE,
            "is_constituent_breadth": False,
            "horizons": {},
            "warnings": [f"Yahoo Finance fetch error: {exc}"],
        }

    horizons_out: dict[str, Any] = {}
    latest_dates: list[str] = []

    for window in HORIZONS:
        key = f"{window}d"
        rsi_s = _calc_rsi_series(clean_closes, window).dropna()
        if rsi_s.empty:
            warnings.append(f"{key}: insufficient bars ({len(clean_closes)}) for {window}-day Index RSI.")
            continue

        aligned_closes = clean_closes.reindex(rsi_s.index)
        history = [
            {
                "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "rsi": round(float(val), 2),
                "index_close": round(float(aligned_closes.loc[dt]), 2),
            }
            for dt, val in rsi_s.items()
        ]

        latest_dt_str = history[-1]["date"]
        latest_dates.append(latest_dt_str)
        latest_val = round(float(rsi_s.iloc[-1]), 2)
        trend_5d = round(float(rsi_s.iloc[-1] - rsi_s.iloc[-6]), 2) if len(rsi_s) >= 6 else None
        below_25 = [
            row["date"]
            for row in history
            if isinstance(row.get("rsi"), (int, float)) and float(row["rsi"]) < 25.0
        ]

        horizons_out[key] = {
            "date": latest_dt_str,
            "most_recent_market_date": latest_dt_str,
            "period": key,
            "rsi_period": window,
            "benchmark": benchmark,
            "scope": DEFAULT_SCOPE,
            "metric_type": METRIC_TYPE,
            "is_constituent_breadth": False,
            "index_close": round(float(aligned_closes.iloc[-1]), 2),
            "index_rsi": latest_val,
            "rsi": latest_val,
            "trend_5d": trend_5d,
            "signal": _derive_rsi_signal(latest_val),
            "last_below_25": below_25[-1] if below_25 else None,
            "history": history,
        }

    as_of_date = max(latest_dates) if latest_dates else None
    payload: dict[str, Any] = {
        "as_of": as_of_date,
        "most_recent_market_date": as_of_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark,
        "scope": DEFAULT_SCOPE,
        "metric_type": METRIC_TYPE,
        "is_constituent_breadth": False,
        "horizons": horizons_out,
        "warnings": warnings,
    }

    if save_json and horizons_out:
        try:
            _save_payload_atomic(payload, target_path)
        except Exception as exc:
            payload["warnings"].append(f"Could not save JSON cache: {exc}")

    return payload


def build_index_rsi_payload(
    output_path: Path | str | None = None,
    benchmark: str = DEFAULT_BENCHMARK,
    period: str = DEFAULT_PERIOD,
    closes: pd.Series | None = None,
) -> dict[str, Any]:
    """Build S&P 500 Index RSI payload with derived signals and `last_below_25`, saving atomically."""
    target = _output_json_path(output_path)
    payload = fetch_yfinance_sp500_rsi_payload(
        benchmark=benchmark,
        period=period,
        save_json=False,
        output_path=target,
        closes=closes,
    )
    for _h_key, h_info in (payload.get("horizons") or {}).items():
        if not isinstance(h_info, dict):
            continue
        h_info.setdefault("metric_type", METRIC_TYPE)
        h_info.setdefault("scope", DEFAULT_SCOPE)
        h_info.setdefault("is_constituent_breadth", False)
        rsi_val = h_info.get("rsi", h_info.get("index_rsi"))
        if isinstance(rsi_val, (int, float)) and np.isfinite(float(rsi_val)):
            rounded = round(float(rsi_val), 2)
            h_info["index_rsi"] = rounded
            h_info["rsi"] = rounded
            h_info["signal"] = _derive_rsi_signal(rounded)
        hist = h_info.get("history") or []
        below_25 = [
            row["date"]
            for row in hist
            if isinstance(row.get("rsi"), (int, float)) and float(row["rsi"]) < 25.0
        ]
        h_info["last_below_25"] = below_25[-1] if below_25 else None

    if payload.get("horizons"):
        try:
            _save_payload_atomic(payload, target)
        except Exception as exc:
            warnings_list = list(payload.get("warnings") or [])
            warnings_list.append(f"Could not save JSON cache: {exc}")
            payload["warnings"] = warnings_list
    return payload


def build_breadth_rsi_payload(
    output_path: Path | str | None = None,
    benchmark: str = DEFAULT_BENCHMARK,
    period: str = DEFAULT_PERIOD,
    closes: pd.Series | None = None,
) -> dict[str, Any]:
    """Backward-compatible alias for `build_index_rsi_payload`."""
    return build_index_rsi_payload(
        output_path=output_path,
        benchmark=benchmark,
        period=period,
        closes=closes,
    )


def load_index_rsi_payload(
    force_refresh: bool = False,
    refresh_if_stale: bool = False,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    benchmark: str = DEFAULT_BENCHMARK,
    period: str = DEFAULT_PERIOD,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Load S&P 500 Index RSI payload from disk when valid and fresh; fetch live
    when `force_refresh=True`, when missing/invalid, or when `refresh_if_stale=True`
    and `is_payload_stale(...)` returns True.
    """
    json_path = _output_json_path(output_path)
    saved = _read_saved_payload(json_path) if not force_refresh else None

    should_fetch = force_refresh or saved is None
    if saved is not None and refresh_if_stale:
        stale, _ = is_payload_stale(saved, max_age_hours=max_age_hours)
        if stale:
            should_fetch = True

    if not should_fetch and saved is not None:
        return saved

    fresh = build_index_rsi_payload(
        output_path=json_path,
        benchmark=benchmark,
        period=period,
    )
    if fresh.get("horizons"):
        return fresh

    fallback = saved if saved is not None else _read_saved_payload(json_path)
    if fallback is not None:
        fallback_warnings = list(fallback.get("warnings") or [])
        fallback_warnings.extend(fresh.get("warnings") or [])
        fallback["warnings"] = fallback_warnings
        return fallback

    return fresh


def load_breadth_rsi_payload(
    force_refresh: bool = False,
    refresh_if_stale: bool = False,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    benchmark: str = DEFAULT_BENCHMARK,
    period: str = DEFAULT_PERIOD,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Backward-compatible alias for `load_index_rsi_payload`."""
    return load_index_rsi_payload(
        force_refresh=force_refresh,
        refresh_if_stale=refresh_if_stale,
        max_age_hours=max_age_hours,
        benchmark=benchmark,
        period=period,
        output_path=output_path,
    )


def payload_to_timeseries_df(payload: dict[str, Any] | None) -> pd.DataFrame:
    """Convert `horizons` history arrays into a date-indexed DataFrame."""
    horizons_map = payload.get("horizons") if isinstance(payload, dict) else {}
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
            raw_rsi = row.get("rsi", row.get("index_rsi"))
            if raw_rsi is not None and np.isfinite(float(raw_rsi)):
                dt = pd.to_datetime(row["date"], errors="coerce")
                if pd.notna(dt):
                    pts[dt] = float(raw_rsi)
        if pts:
            series_by_h[str(h_key)] = pd.Series(pts).sort_index()

    if not series_by_h:
        return pd.DataFrame()

    df = pd.DataFrame(series_by_h).sort_index()
    df.index.name = "Date"
    return df


def build_interactive_rsi_figure(
    ts_df: pd.DataFrame,
    selected_horizons: list[str],
    benchmark: str = DEFAULT_BENCHMARK,
    show_thresholds: bool = True,
) -> go.Figure:
    """Create an interactive Plotly time-series chart for selected S&P 500 Index RSI horizons."""
    fig = go.Figure()

    if ts_df.empty or not selected_horizons:
        fig.update_layout(
            title=f"S&P 500 ({benchmark}) Index RSI Time Series — No Data Selected",
            xaxis_title="Date",
            yaxis_title="Index RSI (0–100)",
            yaxis=dict(range=[0, 100]),
            height=420,
        )
        return fig

    ordered = [h for h in HORIZON_KEYS if h in selected_horizons and h in ts_df.columns] + [
        h for h in selected_horizons if h in ts_df.columns and h not in HORIZON_KEYS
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
                    "Index RSI: %{y:.2f}<extra></extra>"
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
        yaxis_title="Index RSI (0–100)",
        yaxis=dict(range=[0, 100]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=65, b=40),
        height=440,
    )
    return fig


def render_index_rsi_section(
    key_prefix: str = "sp500_index_rsi",
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
) -> None:
    """Render interactive controls, staleness notice, latest-day metrics, and Plotly chart."""
    @st.cache_data(ttl=900, show_spinner=False)
    def _cached_payload(refresh_nonce: int = 0) -> dict[str, Any]:
        return load_index_rsi_payload(
            force_refresh=(refresh_nonce > 0),
            max_age_hours=max_age_hours,
        )

    nonce_key = f"{key_prefix}_refresh_nonce"
    if nonce_key not in st.session_state:
        st.session_state[nonce_key] = 0

    header_col, btn_col = st.columns([5, 1])
    with header_col:
        st.subheader("S&P 500 Index RSI Time Series (14d, 20d, 50d, 200d)")
    with btn_col:
        if st.button("Refresh Index RSI", key=f"{key_prefix}_refresh_btn", width="stretch"):
            st.session_state[nonce_key] += 1
            _cached_payload.clear()
            st.rerun()

    payload = _cached_payload(st.session_state[nonce_key])
    for warn in payload.get("warnings") or []:
        st.warning(str(warn))

    is_stale, stale_msg = is_payload_stale(payload, max_age_hours=max_age_hours)
    if is_stale and payload.get("horizons"):
        st.warning(f"Index RSI payload status: {stale_msg}")

    ts_df = payload_to_timeseries_df(payload)
    horizons_meta = payload.get("horizons") if isinstance(payload.get("horizons"), dict) else {}

    if ts_df.empty:
        st.info(
            "No S&P 500 Index RSI time-series data available yet. "
            "Click **Refresh Index RSI** to pull from Yahoo Finance."
        )
        return

    available_horizons = [h for h in HORIZON_KEYS if h in ts_df.columns]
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
        default_window = min(90, max_pts)
        min_window = min(15, max_pts)
        window_days = st.slider(
            "Lookback Window (trading days)",
            min_value=min_window,
            max_value=max_pts,
            value=default_window,
            key=f"{key_prefix}_window",
        )
    with ctrl3:
        st.write("")
        show_lines = st.checkbox(
            "30/50/70 Levels",
            value=True,
            key=f"{key_prefix}_levels",
        )

    latest_date = payload.get("as_of") or pd.Timestamp(ts_df.index[-1]).strftime("%Y-%m-%d")
    st.caption(
        f"Benchmark: `{payload.get('benchmark', DEFAULT_BENCHMARK)}` · "
        f"Scope: `{payload.get('scope', DEFAULT_SCOPE)}` (single-index RSI, not constituent breadth) · "
        f"Most recent market date: **{latest_date}** · {stale_msg}"
    )

    if selected:
        metric_cols = st.columns(len(selected))
        for idx, h in enumerate(selected):
            h_info = horizons_meta.get(h, {}) if isinstance(horizons_meta.get(h), dict) else {}
            latest_val = h_info.get("index_rsi", h_info.get("rsi", h_info.get("breadth_rsi")))
            delta_5d = h_info.get("trend_5d")
            with metric_cols[idx]:
                st.metric(
                    label=f"Index RSI {h}",
                    value=f"{float(latest_val):.2f}" if isinstance(latest_val, (int, float)) else "N/A",
                    delta=f"{float(delta_5d):+.2f} (5d)" if isinstance(delta_5d, (int, float)) else None,
                )

    filtered_df = ts_df.tail(window_days)
    fig = build_interactive_rsi_figure(
        ts_df=filtered_df,
        selected_horizons=selected,
        benchmark=str(payload.get("benchmark") or DEFAULT_BENCHMARK),
        show_thresholds=show_lines,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_plotly_chart")


def render_breadth_rsi_section(
    key_prefix: str = "sp500_index_rsi",
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
) -> None:
    """Backward-compatible alias for `render_index_rsi_section`."""
    render_index_rsi_section(key_prefix=key_prefix, max_age_hours=max_age_hours)