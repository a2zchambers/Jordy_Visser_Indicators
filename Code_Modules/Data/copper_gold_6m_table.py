"""Combine separate Copper and Gold time series into a 6-month Copper/Gold ratio table."""

from __future__ import annotations

import json
import sys
from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd

try:
    ROOT_DIR = (
        Path(__file__).resolve().parents[2]
        if "Code_Modules" in Path(__file__).parts
        else Path(__file__).resolve().parent
    )
except NameError:
    ROOT_DIR = Path.cwd()

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from config import Parsed_Data

    DEFAULT_PARSED_DIR = Path(getattr(Parsed_Data, "DIR", ROOT_DIR / "Parsed_Data"))
except Exception:
    DEFAULT_PARSED_DIR = ROOT_DIR / "Parsed_Data"

try:
    from gold_timeseries import run_gold_pipeline
except ImportError:
    from Code_Modules.Data.gold_timeseries import run_gold_pipeline

try:
    from copper_timeseries import run_copper_pipeline
except ImportError:
    from Code_Modules.Data.copper_timeseries import run_copper_pipeline

SIX_MONTHS_DAYS = 180
SMA_WINDOW = 20


def _load_series_df(json_path: Path, value_col: str) -> pd.DataFrame:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = payload.get("timeseries") or []
    df = pd.DataFrame(records)
    if df.empty or "date" not in df.columns or value_col not in df.columns:
        return pd.DataFrame(columns=[value_col])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["date", value_col]).drop_duplicates(subset=["date"], keep="last")
    return df.set_index("date").sort_index()[[value_col]]


def build_six_month_copper_gold_table(
    parsed_dir: Path = DEFAULT_PARSED_DIR,
    months_days: int = SIX_MONTHS_DAYS,
    scale_by_1000: bool = True,
    refresh_if_missing: bool = True,
) -> pd.DataFrame:
    """Merge Gold and Copper time series and return a 6-month Copper/Gold ratio table DataFrame."""
    gold_path = parsed_dir / "gold_timeseries.json"
    copper_path = parsed_dir / "copper_timeseries.json"

    if refresh_if_missing and not gold_path.exists():
        run_gold_pipeline(lookback_days=365, output_file=gold_path)
    if refresh_if_missing and not copper_path.exists():
        run_copper_pipeline(lookback_days=365, output_file=copper_path)

    gold_df = _load_series_df(gold_path, "gold")
    copper_df = _load_series_df(copper_path, "copper")

    merged = copper_df.join(gold_df, how="inner").dropna(subset=["copper", "gold"])
    merged = merged[merged["gold"] != 0].sort_index()

    cutoff = pd.Timestamp.now(tz=timezone.utc).tz_localize(None).normalize() - timedelta(
        days=int(months_days)
    )
    six_m = merged[merged.index >= cutoff].copy()
    if six_m.empty:
        six_m = merged.copy()

    raw_ratio = six_m["copper"] / six_m["gold"]
    six_m["raw_ratio"] = raw_ratio.round(6)
    six_m["cu_au_ratio"] = (raw_ratio * 1000.0 if scale_by_1000 else raw_ratio).round(4)
    six_m["ratio_sma_20"] = (
        six_m["cu_au_ratio"].rolling(window=SMA_WINDOW, min_periods=SMA_WINDOW).mean().round(4)
    )
    six_m["pct_vs_sma_20"] = (
        ((six_m["cu_au_ratio"] - six_m["ratio_sma_20"]) / six_m["ratio_sma_20"]) * 100.0
    ).round(2)

    table = six_m.reset_index().rename(columns={"index": "date"})
    table["date"] = pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d")
    table["copper"] = table["copper"].round(4)
    table["gold"] = table["gold"].round(2)
    return table.sort_values("date", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    tbl = build_six_month_copper_gold_table()
    print(tbl.head(15).to_string(index=False))