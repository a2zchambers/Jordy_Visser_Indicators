#!/usr/bin/env python3
"""
utils/helpers.py — Pure utility functions for the Visser Decision Tree.
No Streamlit imports. No network calls. Safe to import anywhere.
"""

import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# ─── Reference to config for staleness_report ─────────────────
# (imported lazily to avoid circular deps)


# ═══════════════════════════════════════════════════════════════
# LOG / CSV
# ═══════════════════════════════════════════════════════════════

def load_log(headers: list[str], filepath) -> pd.DataFrame:
    """Load the daily log CSV. Returns empty DataFrame if file doesn't exist."""
    filepath = Path(filepath)
    if not filepath.exists():
        return pd.DataFrame(columns=headers)
    return pd.read_csv(filepath, parse_dates=["date"])


def log_reading(filepath, headers: list[str], **kw):
    """Append a row to the daily log CSV."""
    filepath = Path(filepath)
    new = not filepath.exists()
    with open(filepath, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        if new:
            w.writeheader()
        w.writerow(kw)


def current_streak(df: pd.DataFrame, column: str, value: str) -> int:
    """Count consecutive days (from most recent) where column == value."""
    if df.empty:
        return 1
    streak = 0
    for _, row in df.iloc[::-1].iterrows():
        if str(row[column]) == str(value):
            streak += 1
        else:
            break
    return streak


# ═══════════════════════════════════════════════════════════════
# JSON I/O
# ═══════════════════════════════════════════════════════════════

def load_json(filepath) -> dict:
    """Load a JSON file. Returns {} if missing or corrupt."""
    filepath = Path(filepath)
    if not filepath.exists():
        return {}
    try:
        return json.loads(filepath.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def atomic_write_json(filepath, data: dict) -> None:
    """Write JSON atomically (tmp → rename). Prevents partial reads."""
    filepath = Path(filepath)
    tmp = filepath.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.rename(filepath)


def is_stale(filepath, stale_hours: int) -> bool:
    """Check if a JSON file is older than stale_hours based on 'fetched_at' field."""
    filepath = Path(filepath)
    data = load_json(filepath)
    if not data or "fetched_at" not in data:
        return True
    try:
        fetched = datetime.fromisoformat(data["fetched_at"])
        return (datetime.now() - fetched).total_seconds() > stale_hours * 3600
    except (ValueError, TypeError):
        return True


def staleness_report(files: dict[str, int], base_dir: Path) -> list[dict]:
    """Check freshness of multiple files.

    Args:
        files: {filename: stale_hours}
        base_dir: Path to the project root.

    Returns:
        [{"file": "baa10y_data.json", "stale": False, "age_hours": 5.2}, ...]
    """
    results = []
    for filename, stale_h in files.items():
        filepath = base_dir / filename
        stale = is_stale(filepath, stale_h)
        age_h = None
        data = load_json(filepath)
        if data and "fetched_at" in data:
            try:
                fetched = datetime.fromisoformat(data["fetched_at"])
                age_h = round((datetime.now() - fetched).total_seconds() / 3600, 1)
            except (ValueError, TypeError):
                pass
        results.append({"file": filename, "stale": stale, "age_hours": age_h})
    return results


# ═══════════════════════════════════════════════════════════════
# RETRY
# ═══════════════════════════════════════════════════════════════

def retry(func, *args, retries=3, backoff=2, **kwargs):
    """Call func with exponential backoff on exception.

    Usage:
        data = retry(requests.get, url, retries=3, backoff=2, timeout=30)
    """
    last_err = None
    for attempt in range(retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(backoff ** attempt)
    raise last_err


# ═══════════════════════════════════════════════════════════════
# TECHNICAL INDICATORS
# ═══════════════════════════════════════════════════════════════

def compute_rsi(closes: pd.Series, period: int = 14) -> float | None:
    """Compute RSI from a Series of closing prices. Returns latest value."""
    if len(closes) < period + 1:
        return None
    delta = closes.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    if pd.isna(val):
        return None
    return float(val)


def compute_rsi_series(closes: pd.Series, period: int = 14) -> pd.Series:
    """Compute full RSI series (for plotting)."""
    if len(closes) < period + 1:
        return pd.Series(index=closes.index, dtype=float)
    delta = closes.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def compute_sma(closes: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return closes.rolling(period).mean()


def compute_ema(closes: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return closes.ewm(span=period, adjust=False).mean()


def compute_macd(closes: pd.Series, fast=12, slow=26, signal=9) -> tuple:
    """MACD: returns (macd_line, signal_line, histogram)."""
    ema_fast = compute_ema(closes, fast)
    ema_slow = compute_ema(closes, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger(closes: pd.Series, period=20, num_std=2) -> tuple:
    """Bollinger Bands: returns (upper, middle, lower)."""
    middle = compute_sma(closes, period)
    std = closes.rolling(period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower


def compute_atr(highs: pd.Series, lows: pd.Series, closes: pd.Series, period=14) -> pd.Series:
    """Average True Range (volatility measure)."""
    prev_close = closes.shift(1)
    tr = pd.concat([
        highs - lows,
        (highs - prev_close).abs(),
        (lows - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ═══════════════════════════════════════════════════════════════
# STATISTICAL HELPERS (Z-Score, Percentile)
# ═══════════════════════════════════════════════════════════════

def z_score(value: float, series: list | pd.Series) -> float | None:
    """Z-score of a value relative to a series.

    Used for the "Extreme (Z>2σ)" flag in Gate 2.
    """
    if len(series) < 10:
        return None
    s = list(series)
    mean = sum(s) / len(s)
    variance = sum((x - mean) ** 2 for x in s) / (len(s) - 1)
    std = variance ** 0.5
    if std == 0:
        return 0.0
    return (value - mean) / std


def is_extreme(value: float, series: list, threshold: float = 2.0) -> bool:
    """True if |z_score(value, series)| > threshold."""
    z = z_score(value, series)
    return z is not None and abs(z) > threshold


def percentile_rank(value: float, series: list) -> float:
    """What % of the series is below this value (0–100)."""
    if not series:
        return 0.0
    below = sum(1 for x in series if x < value)
    return (below / len(series)) * 100


def annualized_volatility(returns: list[float]) -> float:
    """Annualized volatility from a list of daily returns."""
    if len(returns) < 2:
        return 0.0
    mean_r = sum(returns) / len(returns)
    var = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
    return (var ** 0.5) * (252 ** 0.5)


# ═══════════════════════════════════════════════════════════════
# NUMERIC SAFETY
# ═══════════════════════════════════════════════════════════════

def safe_float(val, default: float = 0.0) -> float:
    """Convert to float, return default on failure."""
    try:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns default instead of ZeroDivisionError."""
    if denominator == 0:
        return default
    return numerator / denominator


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))


# ═══════════════════════════════════════════════════════════════
# DATE / TRADING DAY UTILITIES
# ═══════════════════════════════════════════════════════════════

def is_trading_day(dt: datetime | None = None) -> bool:
    """True if dt is a weekday (Mon–Fri). Doesn't check holidays."""
    if dt is None:
        dt = datetime.now()
    return dt.weekday() < 5


def business_days_since(dt: datetime) -> int:
    """Count business days between dt and now."""
    count = 0
    current = dt
    now = datetime.now()
    while current < now:
        current += timedelta(days=1)
        if current.weekday() < 5:
            count += 1
    return count


def last_trading_day(dt: datetime | None = None) -> datetime:
    """Return the most recent trading day (going back from dt)."""
    if dt is None:
        dt = datetime.now()
    while dt.weekday() >= 5:
        dt -= timedelta(days=1)
    return dt


def days_since(dt: datetime) -> int:
    """Calendar days between dt and now."""
    return (datetime.now() - dt).days


# ═══════════════════════════════════════════════════════════════
# FORMATTING
# ═══════════════════════════════════════════════════════════════

def fmt_price(x) -> str:
    """$1,234.56 or —"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"${x:,.2f}"


def fmt_pct(x, signed: bool = True) -> str:
    """+5.2% or 5.2% or —"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


def fmt_bps(x) -> str:
    """520 bps or —"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{x:.0f} bps"


def fmt_mcap(x) -> str:
    """$2.4T or $45B or —"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    if x >= 1e12:
        return f"${x/1e12:,.1f}T"
    return f"${x/1e9:,.0f}B"


def fmt_rsi(x) -> str:
    """52.3 or —"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{x:.1f}"


def fmt_num(x, decimals: int = 2) -> str:
    """4459.47 or —"""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{x:,.{decimals}f}"


def fmt_str(x) -> str:
    """Pass-through or —"""
    return str(x) if x else "—"


# ═══════════════════════════════════════════════════════════════
# SIGNAL AGGREGATION
# ═══════════════════════════════════════════════════════════════

def majority_vote(signals: list[bool], threshold: float = 0.5) -> bool:
    """True if >= threshold fraction of signals are True."""
    if not signals:
        return False
    return sum(signals) / len(signals) >= threshold


def any_red(statuses: list[str]) -> bool:
    """True if any status is 'red'."""
    return "red" in statuses


def count_by_status(statuses: list[str]) -> dict:
    """Count red/green/yellow/unknown."""
    return {
        "red": statuses.count("red"),
        "green": statuses.count("green"),
        "yellow": statuses.count("yellow"),
        "unknown": statuses.count("unknown"),
    }


def status_emoji(status: str) -> str:
    """🔴 / 🟢 / 🟡 / ⚪"""
    return {
        "red": "🔴",
        "green": "🟢",
        "yellow": "🟡",
        "unknown": "⚪",
    }.get(status, "⚪")


# ═══════════════════════════════════════════════════════════════
# TREND DETECTION
# ═══════════════════════════════════════════════════════════════

def trend_20d(observations: list[dict], key: str = "value", threshold: float = 0.01) -> str:
    """Determine trend from last 20 observations.

    Args:
        observations: [{"date": ..., "value": ...}, ...]
        key: which field to compare
        threshold: relative change threshold (0.01 = 1%)

    Returns:
        "rising" | "falling" | "flat"
    """
    if len(observations) < 20:
        return "flat"
    recent = observations[-20:]
    first = recent[0].get(key, 0)
    last = recent[-1].get(key, 0)
    if first == 0:
        return "flat"
    change = (last - first) / abs(first)
    if change > threshold:
        return "rising"
    elif change < -threshold:
        return "falling"
    return "flat"


def consecutive_direction(observations: list[dict], key: str = "value", n: int = 3) -> str:
    """Check if last n observations are all same direction.

    Returns: "up" | "down" | "mixed"
    """
    if len(observations) < n + 1:
        return "mixed"
    recent = observations[-(n + 1):]
    diffs = [recent[i+1].get(key, 0) - recent[i].get(key, 0) for i in range(n)]
    if all(d > 0 for d in diffs):
        return "up"
    elif all(d < 0 for d in diffs):
        return "down"
    return "mixed"

def append_daily_log(filepath, headers: list[str], **kw):
    """Alias for log_reading to satisfy imports."""
    log_reading(filepath, headers, **kw)

def update_position_csv(filepath, headers: list[str], **kw):
    """Update or append position records in a CSV file."""
    filepath = Path(filepath)
    new = not filepath.exists()
    with open(filepath, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        if new:
            w.writeheader()
        w.writerow(kw)