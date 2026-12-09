#!/usr/bin/env python3
"""
Factor_V.py — Parse AQR factor Excel files (QMJ, VME, BAB) and
compute Factor V. Save to qmj_data.json.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd

# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# --- Ensure project root is in sys.path ---
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# --- Paths with Fallback Check (Root vs Source_Data) ---
try:
    from config import QMJ_FILE, VME_FILE, BAB_FILE, Parsed_Data
    Parsed_Data.ensure_dir()
    OUTPUT_FILE = Parsed_Data.QMJ
except Exception:
    BASE_DIR = ROOT_DIR
    OUTPUT_FILE = BASE_DIR / "Parsed_Data" / "qmj_data.json"
    Parsed_Data = None

def _get_file_path(filename: str) -> Path:
    p1 = ROOT_DIR / "Source_Data" / filename
    if p1.exists():
        return p1
    p2 = ROOT_DIR / filename
    if p2.exists():
        return p2
    return p1

QMJ_FILE = _get_file_path("Quality Minus Junk Factors Monthly.xlsx")
VME_FILE = _get_file_path("Value and Momentum Everywhere Factors Monthly.xlsx")
BAB_FILE = _get_file_path("Betting_Against_Beta_Equity_Factors_Monthly.xlsx")

LOOKBACK_MONTHS = 60  # 5 years of monthly data


def find_sheet(xlsx_path: Path, preferred: str) -> str:
    xl = pd.ExcelFile(str(xlsx_path))
    for sheet in xl.sheet_names:
        if sheet.strip().lower() == preferred.lower():
            return sheet
    for sheet in xl.sheet_names:
        if preferred.lower() in sheet.lower():
            return sheet
    return xl.sheet_names[0]


def _read_excel_smart(path: Path, sheet: str) -> pd.DataFrame:
    """Infallible AQR header finder: checks for a literal cell equal to 'DATE' or 'MONTH'."""
    raw_df = pd.read_excel(str(path), sheet_name=sheet, header=None)
    header_row_idx = 0
    for idx, row in raw_df.iterrows():
        row_vals = [str(val).strip().upper() for val in row.values if pd.notna(val)]
        if "DATE" in row_vals or "MONTH" in row_vals:
            header_row_idx = idx
            break

    df = pd.read_excel(str(path), sheet_name=sheet, header=header_row_idx)
    df.columns = [str(c).strip() for c in df.columns]
    logger.info(f"  Loaded sheet '{sheet}' from row index {header_row_idx}")
    return df


def _read_vme_smart(path: Path, sheet: str) -> pd.DataFrame:
    """Specialized reader for VME using MultiIndex headers (Rows 20 & 21) to capture US Equities group."""
    raw_df = pd.read_excel(str(path), sheet_name=sheet, header=None)
    header_row_idx = 21  # Default for VME
    for idx, row in raw_df.iterrows():
        row_vals = [str(val).strip().upper() for val in row.values if pd.notna(val)]
        if "DATE" in row_vals or "MONTH" in row_vals:
            header_row_idx = idx
            break

    # Read with multi-index header (category row above metric row)
    df = pd.read_excel(str(path), sheet_name=sheet, header=[header_row_idx - 1, header_row_idx])
    logger.info(f"  Loaded VME sheet '{sheet}' with MultiIndex headers from rows {header_row_idx-1} and {header_row_idx}")
    return df


def _find_usa_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if str(col).strip().upper() == "USA":
            return col
    raise ValueError(f"Could not find 'USA' column. Available: {list(df.columns)}")


def _extract_numeric_series(df: pd.DataFrame, col_tuple_or_name) -> pd.DataFrame:
    """Extract a clean numeric time series, handling both flat and MultiIndex columns."""
    if isinstance(df.columns, pd.MultiIndex):
        date_col = None
        for col in df.columns:
            if str(col[1]).lower().strip() in ("date", "month", "period", "time"):
                date_col = col
                break
        if date_col is None:
            date_col = df.columns[0]
        subset = df[[date_col, col_tuple_or_name]].copy()
        subset.columns = ["date", "value"]
    else:
        date_col = None
        for col in df.columns:
            col_lower = str(col).lower().strip()
            if col_lower in ("date", "month", "period", "time"):
                date_col = col
                break
        if date_col is None:
            date_col = df.columns[0]
        subset = df[[date_col, col_tuple_or_name]].copy()
        subset.columns = ["date", "value"]

    subset["value"] = pd.to_numeric(subset["value"], errors="coerce")
    subset = subset.dropna(subset=["value"])

    subset["date"] = pd.to_datetime(subset["date"], errors="coerce", format="mixed")
    subset = subset.dropna(subset=["date"]).sort_values("date")

    if len(subset) > LOOKBACK_MONTHS:
        subset = subset.tail(LOOKBACK_MONTHS)

    return subset


def compute_trend(series: pd.Series, lookback: int = 12) -> str:
    if len(series) < 3:
        return "flat"
    recent = series.tail(min(lookback, len(series)))
    first = float(recent.iloc[0])
    last = float(recent.iloc[-1])
    if first == 0:
        return "flat"
    change_pct = (last - first) / abs(first) * 100
    if change_pct > 5:
        return "rising"
    elif change_pct < -5:
        return "falling"
    return "flat"


def compute_signal_from_series(series: pd.Series, lookback: int = 6) -> str:
    if len(series) < 3:
        return "normal"
    recent = series.tail(lookback)
    negative_months = sum(1 for v in recent if float(v) < 0)
    if negative_months >= 3:
        return "inverted"
    return "normal"


def atomic_write_json(filepath: Path, data: dict) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp = filepath.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.rename(filepath)


def parse_qmj(path: Path) -> dict:
    logger.info(f"  Parsing: {path.name}")
    if not path.exists():
        logger.warning(f"  File not found: {path}")
        return {}
    sheet = find_sheet(path, "QMJ Factors")
    df = _read_excel_smart(path, sheet)
    col = _find_usa_column(df)
    series = _extract_numeric_series(df, col)
    if series.empty:
        return {}
    return {
        "source": path.name,
        "sheet": sheet,
        "column": str(col),
        "latest_date": series["date"].iloc[-1].strftime("%Y-%m"),
        "latest_value": float(series["value"].iloc[-1]),
        "signal": compute_signal_from_series(series["value"]),
        "trend": compute_trend(series["value"], lookback=12),
        "history": [{"date": r.date.strftime("%Y-%m"), "value": float(r.value)} for r in series.itertuples()],
    }


def parse_vme(path: Path) -> dict:
    logger.info(f"  Parsing: {path.name}")
    if not path.exists():
        logger.warning(f"  File not found: {path}")
        return {}
    sheet = find_sheet(path, "VME")
    df = _read_vme_smart(path, sheet)
    result = {}

    # Locate US Equities columns using MultiIndex (Category + Metric)
    mom_col = None
    val_col = None
    for col in df.columns:
        category_str = str(col[0]).upper()
        metric_str = str(col[1]).upper()
        if "U.S." in category_str or "US" in category_str or "USA" in category_str:
            if "MOM" in metric_str:
                mom_col = col
            elif "VAL" in metric_str:
                val_col = col

    # Fallback search if exact category tuple isn't matched
    if not mom_col:
        for col in df.columns:
            if "MOMLS_VME_US90" in str(col[1]).upper():
                mom_col = col
                break
    if not val_col:
        for col in df.columns:
            if "VALLS_VME_US90" in str(col[1]).upper():
                val_col = col
                break

    try:
        if mom_col:
            mom_series = _extract_numeric_series(df, mom_col)
            if not mom_series.empty:
                result["momentum"] = {
                    "column": f"{mom_col[0]} → {mom_col[1]}",
                    "latest_date": mom_series["date"].iloc[-1].strftime("%Y-%m"),
                    "latest_value": float(mom_series["value"].iloc[-1]),
                    "trend": compute_trend(mom_series["value"], lookback=12),
                    "history": [{"date": r.date.strftime("%Y-%m"), "value": float(r.value)} for r in mom_series.itertuples()],
                }
                logger.info(f"  Momentum: '{mom_col[1]}' under '{mom_col[0]}' → {result['momentum']['latest_value']:.4f}")
    except Exception as e:
        logger.warning(f"  Momentum: {e}")

    try:
        if val_col:
            val_series = _extract_numeric_series(df, val_col)
            if not val_series.empty:
                result["value"] = {
                    "column": f"{val_col[0]} → {val_col[1]}",
                    "latest_date": val_series["date"].iloc[-1].strftime("%Y-%m"),
                    "latest_value": float(val_series["value"].iloc[-1]),
                    "trend": compute_trend(val_series["value"], lookback=12),
                    "history": [{"date": r.date.strftime("%Y-%m"), "value": float(r.value)} for r in val_series.itertuples()],
                }
                logger.info(f"  Value: '{val_col[1]}' under '{val_col[0]}' → {result['value']['latest_value']:.4f}")
    except Exception as e:
        logger.warning(f"  Value: {e}")

    return result


def parse_bab(path: Path) -> dict:
    logger.info(f"  Parsing: {path.name}")
    if not path.exists():
        logger.warning(f"  File not found: {path}")
        return {}
    sheet = find_sheet(path, "BAB Factors")
    df = _read_excel_smart(path, sheet)
    col = _find_usa_column(df)
    series = _extract_numeric_series(df, col)
    if series.empty:
        return {}
    return {
        "source": path.name,
        "sheet": sheet,
        "column": str(col),
        "latest_date": series["date"].iloc[-1].strftime("%Y-%m"),
        "latest_value": float(series["value"].iloc[-1]),
        "trend": compute_trend(series["value"], lookback=12),
        "history": [{"date": r.date.strftime("%Y-%m"), "value": float(r.value)} for r in series.itertuples()],
    }


def compute_factor_v(qmj_data: dict, vme_data: dict, bab_data: dict) -> dict:
    """Factor V = (Momentum + Value + Quality + BAB) / 4."""
    components = {}

    if "momentum" in vme_data:
        components["momentum"] = {
            "latest": vme_data["momentum"]["latest_value"],
            "date": vme_data["momentum"]["latest_date"],
            "trend": vme_data["momentum"]["trend"],
            "history": vme_data["momentum"]["history"],
        }

    if "value" in vme_data:
        components["value"] = {
            "latest": vme_data["value"]["latest_value"],
            "date": vme_data["value"]["latest_date"],
            "trend": vme_data["value"]["trend"],
            "history": vme_data["value"]["history"],
        }

    if qmj_data:
        components["quality"] = {
            "latest": qmj_data["latest_value"],
            "date": qmj_data["latest_date"],
            "trend": qmj_data["trend"],
            "history": qmj_data["history"],
        }

    if bab_data:
        components["bab"] = {
            "latest": bab_data["latest_value"],
            "date": bab_data["latest_date"],
            "trend": bab_data["trend"],
            "history": bab_data["history"],
        }

    if not components:
        return {}

    latest_values = [c["latest"] for c in components.values()]
    factor_v_latest = sum(latest_values) / len(latest_values)

    all_dates = set()
    for comp in components.values():
        for point in comp.get("history", []):
            all_dates.add(point["date"])

    factor_v_history = []
    if all_dates:
        sorted_dates = sorted(all_dates)
        lookups = {name: {p["date"]: p["value"] for p in comp.get("history", [])} for name, comp in components.items()}
        for date in sorted_dates:
            vals = [lookups[name][date] for name in lookups if date in lookups[name]]
            if vals:
                factor_v_history.append({
                    "date": date,
                    "value": round(sum(vals) / len(vals), 4),
                    "components_available": len(vals),
                })

    factor_v_trend = "flat"
    if len(factor_v_history) >= 6:
        six_ago = factor_v_history[-6]["value"]
        now = factor_v_history[-1]["value"]
        if six_ago != 0:
            change = (now - six_ago) / abs(six_ago) * 100
            if change < -5:
                factor_v_trend = "falling_from_highs"
            elif change > 5:
                factor_v_trend = "rising_from_lows"

    return {
        "formula": "(Momentum + Value + Quality + BAB) / 4",
        "components": {k: {"latest": v["latest"], "date": v["date"], "trend": v["trend"]} for k, v in components.items()},
        "latest_value": round(factor_v_latest, 4),
        "latest_date": max(c["date"] for c in components.values()),
        "factor_v_trend": factor_v_trend,
        "history": factor_v_history,
    }


if __name__ == "__main__":
    logger.info("Parsing AQR factor files...")

    qmj_data = parse_qmj(QMJ_FILE)
    vme_data = parse_vme(VME_FILE)
    bab_data = parse_bab(BAB_FILE)

    factor_v = compute_factor_v(qmj_data, vme_data, bab_data)

    results = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "momentum": vme_data.get("momentum", {}),
        "value": vme_data.get("value", {}),
        "quality": qmj_data or {},
        "BAB": bab_data or {},
        "Factor_V": factor_v or {},
        "sources": {"qmj": qmj_data or {}, "vme": vme_data or {}, "bab": bab_data or {}},
        "factor_v": factor_v or {},
        "latest_signal": qmj_data.get("signal", "normal") if qmj_data else "normal",
        "factor_v_trend": factor_v.get("factor_v_trend", "flat") if factor_v else "flat",
        "factor_v_latest": factor_v.get("latest_value", 0.0) if factor_v else 0.0,
    }

    if any([qmj_data, vme_data, bab_data, factor_v]):
        atomic_write_json(OUTPUT_FILE, results)
        logger.info(f"Saved to {OUTPUT_FILE}")
        logger.info("Parsing complete and structured successfully!")
    else:
        logger.error("No data extracted. Check file paths.")