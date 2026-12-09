#!/usr/bin/env python3
"""
Code_Modules/Data/excel_loader.py — Parses AQR Factor Excel workbooks (BAB, QMJ, VME)
and S&P 500 constituents CSV into structures consumed by app.py, scoring.py, and dashboard.py.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pandas as pd

BAB_FILENAME = "Betting_Against_Beta_Equity_Factors_Monthly.xlsx"
QMJ_FILENAME = "Quality Minus Junk Factors Monthly.xlsx"
VME_FILENAME = "Value and Momentum Everywhere Factors Monthly.xlsx"
CONSTITUENTS_FILENAME = "sp500_constituents.csv"


def _resolve_data_file(base_dir: str | Path, filename: str) -> Path | None:
    """Resolve a data file across base_dir, Source_Data/, and data/."""
    root = Path(base_dir)
    candidates = [
        root / filename,
        root / "Source_Data" / filename,
        root / "data" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _detect_header_skiprows(path: Path, sheet_name: str, fallback_skiprows: int) -> int:
    """Locate the row index containing 'DATE' in AQR workbooks, falling back safely."""
    try:
        preview = pd.read_excel(path, sheet_name=sheet_name, nrows=30, header=None)
        for idx, row in preview.iterrows():
            row_vals = [str(v).strip().upper() for v in row.tolist() if pd.notna(v)]
            if "DATE" in row_vals:
                return int(idx)
    except Exception:
        pass
    return fallback_skiprows


def _read_aqr_sheet(path: Path, sheet_name: str, fallback_skiprows: int) -> pd.DataFrame:
    """Read an AQR factor sheet using dynamic header detection with a fallback skiprows."""
    skiprows = _detect_header_skiprows(path, sheet_name, fallback_skiprows)
    df = pd.read_excel(path, sheet_name=sheet_name, skiprows=skiprows)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _clean_aqr_df(df: pd.DataFrame, date_col: str = "DATE") -> pd.DataFrame:
    """Filter out footer disclosures and parse dates cleanly."""
    if date_col not in df.columns:
        return pd.DataFrame(columns=[date_col])
    cleaned = df.dropna(subset=[date_col]).copy()
    cleaned = cleaned[cleaned[date_col].astype(str).str.contains(r"/|-", na=False)]
    cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[date_col])
    return cleaned.sort_values(date_col).reset_index(drop=True)


def parse_aqr_factors(base_dir: str | Path = ".") -> dict:
    """
    Reads BAB, QMJ, and VME Excel files from base_dir (or Source_Data),
    returning a unified dictionary compatible with render_macro_signals and render_factor_v_chart.
    """
    bab_path = _resolve_data_file(base_dir, BAB_FILENAME)
    qmj_path = _resolve_data_file(base_dir, QMJ_FILENAME)
    vme_path = _resolve_data_file(base_dir, VME_FILENAME)

    result: dict = {
        "fetched_at": datetime.now().isoformat(),
        "latest_signal": "normal",
        "factor_v_trend": "neutral",
        "factor_v_history": [],
        "history": [],
    }

    frames: list[pd.DataFrame] = []

    # 1. Parse QMJ Factors (CP5)
    if qmj_path is not None:
        qmj_raw = _read_aqr_sheet(qmj_path, sheet_name="QMJ Factors", fallback_skiprows=18)
        qmj_clean = _clean_aqr_df(qmj_raw)
        if {"DATE", "USA"}.issubset(qmj_clean.columns):
            qmj_df = qmj_clean[["DATE", "USA"]].rename(columns={"USA": "qmj_ret"}).copy()
            qmj_df["qmj_ret"] = pd.to_numeric(qmj_df["qmj_ret"], errors="coerce")
            frames.append(qmj_df)

            qmj_non_null = qmj_df["qmj_ret"].dropna()
            if not qmj_non_null.empty:
                recent_qmj = qmj_non_null.tail(3).mean()
                result["latest_signal"] = "inverted" if recent_qmj < 0 else "normal"
                result["qmj_latest_us"] = float(qmj_non_null.iloc[-1])

    # 2. Parse BAB Factors (CP7 component)
    if bab_path is not None:
        bab_raw = _read_aqr_sheet(bab_path, sheet_name="BAB Factors", fallback_skiprows=18)
        bab_clean = _clean_aqr_df(bab_raw)
        if {"DATE", "USA"}.issubset(bab_clean.columns):
            bab_df = bab_clean[["DATE", "USA"]].rename(columns={"USA": "bab_ret"}).copy()
            bab_df["bab_ret"] = pd.to_numeric(bab_df["bab_ret"], errors="coerce")
            frames.append(bab_df)

    # 3. Parse VME Factors — Value & Momentum (CP7 components)
    if vme_path is not None:
        vme_raw = _read_aqr_sheet(vme_path, sheet_name="VME Factors", fallback_skiprows=21)
        vme_clean = _clean_aqr_df(vme_raw)
        needed_vme = {"DATE", "VALLS_VME_US90", "MOMLS_VME_US90"}
        if needed_vme.issubset(vme_clean.columns):
            vme_df = vme_clean[["DATE", "VALLS_VME_US90", "MOMLS_VME_US90"]].rename(
                columns={"VALLS_VME_US90": "val_ret", "MOMLS_VME_US90": "mom_ret"}
            ).copy()
            vme_df["val_ret"] = pd.to_numeric(vme_df["val_ret"], errors="coerce")
            vme_df["mom_ret"] = pd.to_numeric(vme_df["mom_ret"], errors="coerce")
            frames.append(vme_df)

    # 4. Merge into Factor V Composite History (last 36 months for UI charts)
    if frames:
        merged = frames[0]
        for nxt in frames[1:]:
            merged = pd.merge(merged, nxt, on="DATE", how="outer")

        value_cols = [c for c in merged.columns if c != "DATE"]
        merged = merged.sort_values("DATE").dropna(how="all", subset=value_cols)
        recent = merged.tail(36).fillna(0.0).copy()

        factor_pairs = [
            ("qmj_ret", "quality"),
            ("bab_ret", "bab"),
            ("val_ret", "value"),
            ("mom_ret", "momentum"),
        ]
        for ret_col, idx_col in factor_pairs:
            if ret_col in recent.columns:
                recent[idx_col] = (1.0 + recent[ret_col]).cumprod() * 100.0

        def_cols = [c for c in ["quality", "bab", "value"] if c in recent.columns]
        if def_cols and "momentum" in recent.columns:
            mom_safe = recent["momentum"].replace(0, pd.NA)
            recent["factor_v"] = (recent[def_cols].mean(axis=1) / mom_safe) * 100.0
        elif def_cols:
            recent["factor_v"] = recent[def_cols].mean(axis=1)

        if "factor_v" in recent.columns and len(recent["factor_v"].dropna()) >= 6:
            fv_series = recent["factor_v"].dropna()
            fv_now = float(fv_series.iloc[-1])
            fv_6m_max = float(fv_series.tail(6).max())
            fv_6m_min = float(fv_series.tail(6).min())
            if fv_now < fv_6m_max * 0.97:
                result["factor_v_trend"] = "falling_from_highs"
            elif fv_now > fv_6m_min * 1.03:
                result["factor_v_trend"] = "rising_from_lows"

        recent["date"] = recent["DATE"].dt.strftime("%Y-%m-%d")
        keep_cols = [
            c
            for c in ["date", "factor_v", "momentum", "value", "quality", "bab"]
            if c in recent.columns
        ]
        records = recent[keep_cols].to_dict(orient="records")
        result["factor_v_history"] = records
        result["history"] = records

    return result


def load_constituents_map(base_dir: str | Path = ".") -> pd.DataFrame:
    """Load sp500_constituents.csv with standardized Ticker and Sector columns."""
    path = _resolve_data_file(base_dir, CONSTITUENTS_FILENAME)
    if path is None:
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df.rename(
        columns={
            "Symbol": "Ticker",
            "GICS Sector": "Sector",
            "GICS Sub-Industry": "Sub-Industry",
        }
    )