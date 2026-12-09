"""
combine_data.py
Reads parsed JSON and AQR Excel sources, normalizes schemas, and outputs combined.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# --- Ensure parent root directory ('Jordy Visser') is in sys.path ---
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402

# ─── CONFIG ────────────────────────────────────────────────────────────
SOURCES = [
    # Macro & Breadth JSON Sources
    {"path": config.EMPSIT_FILE, "format": "json", "label": "empsit", "record_key": "observations"},
    {"path": config.BAA10Y_FILE, "format": "json", "label": "baa10y", "record_key": "observations"},
    {"path": config.LSTA_LOAN_FILE, "format": "json", "label": "lsta_loan", "record_key": None},
    {"path": config.LSTA_TS_FILE, "format": "json", "label": "lsta_ts", "record_key": "observations"},
    {"path": config.VIX6M_FILE, "format": "json", "label": "vix6m", "record_key": "observations"},
    {"path": config.MARGIN_FILE, "format": "json", "label": "sp500_margin", "record_key": "observations"},
    {"path": config.BREADTH_FILE, "format": "json", "label": "breadth_rsi", "record_key": "history", "horizon": "200d"},
    {"path": config.BREADTH_14D_FILE, "format": "json", "label": "breadth_rsi_14d", "record_key": "history", "horizon": "14d"},
    {"path": config.BREADTH_20D_FILE, "format": "json", "label": "breadth_rsi_20d", "record_key": "history", "horizon": "20d"},
    {"path": config.BREADTH_50D_FILE, "format": "json", "label": "breadth_rsi_50d", "record_key": "history", "horizon": "50d"},

    # Constituent RSI JSON Sources (use "rows" in snapshot JSONs)
    {"path": config.SP500_RSI_FILE, "format": "json", "label": "sp500_rsi", "record_key": "rows", "horizon": "14d"},
    {"path": config.SP500_RSI_20D_FILE, "format": "json", "label": "sp500_rsi", "record_key": "rows", "horizon": "20d"},
    {"path": config.SP500_RSI_50D_FILE, "format": "json", "label": "sp500_rsi", "record_key": "rows", "horizon": "50d"},
    {"path": config.SP500_RSI_200D_FILE, "format": "json", "label": "sp500_rsi", "record_key": "rows", "horizon": "200d"},

    # AQR Excel Sources
    {"path": config.BAB_FILE, "format": "excel", "label": "bab_factors", "sheet": 0},
    {"path": config.VME_FILE, "format": "excel", "label": "vme_factors", "sheet": 0},
    {"path": config.QMJ_FILE, "format": "excel", "label": "qmj_factors", "sheet": 0},
]

OUTPUT = config.Parsed_Data.DIR / "combined.csv"

COLUMN_MAPS = {
    "empsit": {"observation_date": "date"},
    "baa10y": {"observation_date": "date"},
    "lsta_ts": {"observation_date": "date"},
    "vix6m": {"observation_date": "date"},
}

FALLBACK_RECORD_KEYS = ("rows", "history", "observations", "data")


# ─── READ ──────────────────────────────────────────────────────────────
def _extract_json_df(raw: object, preferred_key: str | None) -> pd.DataFrame:
    """Extract a DataFrame from a JSON object using preferred_key with safe fallbacks."""
    if isinstance(raw, dict):
        keys_to_try = [k for k in (preferred_key, *FALLBACK_RECORD_KEYS) if k]
        for key in keys_to_try:
            if key in raw and isinstance(raw[key], list):
                return pd.DataFrame(raw[key])
        return pd.DataFrame.from_dict(raw, orient="index").reset_index()
    return pd.DataFrame(raw)


def read_source(src: dict) -> pd.DataFrame:
    path = Path(src["path"])
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    fmt = src.get("format")
    if fmt == "json":
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        df = _extract_json_df(raw, src.get("record_key"))
    elif fmt == "excel":
        df = pd.read_excel(path, sheet_name=src.get("sheet", 0))
    else:
        raise ValueError(f"Unknown format: {fmt}")

    df = df.copy()
    df["_source"] = src["label"]
    if src.get("horizon"):
        df["_horizon"] = src["horizon"]
    return df


# ─── NORMALIZE ─────────────────────────────────────────────────────────
def normalize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
    if label in COLUMN_MAPS:
        out = out.rename(columns=COLUMN_MAPS[label])
    return out


# ─── MAIN ──────────────────────────────────────────────────────────────
def main() -> pd.DataFrame:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    for src in SOURCES:
        print(f"  Reading {src['label']} ({Path(src['path']).name}) ...")
        try:
            df = read_source(src)
            df = normalize(df, src["label"])
            frames.append(df)
            print(f"    → {len(df)} rows, {len(df.columns)} cols")
        except FileNotFoundError as e:
            print(f"    [Skipped] {e}")

    if not frames:
        raise RuntimeError("No data sources were loaded; check file paths in config.py.")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(OUTPUT, index=False)
    print(f"\n✓ Done. {len(combined)} total rows → {OUTPUT}")
    return combined


if __name__ == "__main__":
    main()