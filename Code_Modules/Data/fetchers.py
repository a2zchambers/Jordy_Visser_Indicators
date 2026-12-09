"""
Code_Modules/Data/fetchers.py — Parser runner and cached JSON market data loader.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from config import BASE_DIR, Parsed_Data, Parsers

PARSER_SCRIPTS: list[str] = [
    "breadth_rsi.py",
    "breadth_rsi_14d.py",
    "breadth_rsi_20d.py",
    "breadth_rsi_50d.py",
    "sp500_margin.py",
    "Factor_V.py",
    "parse_vix6m.py",
    "parse_baa10y.py",
    "parse_empsit.py",
    "parse_lsta_timeseries.py",
]

JSON_FILE_MAP: dict[str, str] = {
    "breadth_rsi": "breadth_rsi.json",
    "breadth_rsi_200d": "breadth_rsi.json",
    "breadth_rsi_14d": "breadth_rsi_14d.json",
    "breadth_rsi_20d": "breadth_rsi_20d.json",
    "breadth_rsi_50d": "breadth_rsi_50d.json",
    "sp500_margin": "sp500_margin.json",
    "vix6m": "vix6m_data.json",
    "baa10y": "baa10y_data.json",
    "lsta_timeseries": "lsta_timeseries.json",
    "qmj": "qmj_data.json",
    "qmj_data": "qmj_data.json",
    "sp500_rsi": "sp500_rsi.json",
    "sp500_rsi_14d": "sp500_rsi.json",
    "sp500_rsi_20d": "sp500_rsi_20d.json",
    "sp500_rsi_50d": "sp500_rsi_50d.json",
    "sp500_rsi_200d": "sp500_rsi_200d.json",
    "empsit": "empsit_data.json",
}


def _resolve_parser_script(script_name: str) -> Path | None:
    """Locate a parser script in Parsers.DIR first, then BASE_DIR."""
    candidates = [
        Path(Parsers.DIR) / script_name,
        Path(BASE_DIR) / script_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def run_all_parsers(timeout_s: int = 90) -> dict[str, bool]:
    """Automatically run background Python parsers to generate fresh JSON data."""
    Parsed_Data.ensure_dir()
    results: dict[str, bool] = {}

    for script in PARSER_SCRIPTS:
        script_path = _resolve_parser_script(script)
        if script_path is None:
            continue
        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            results[script] = True
        except Exception as exc:
            print(f"Warning: Failed to auto-run {script}: {exc}")
            results[script] = False

    return results


def _load_json_dict(path: Path) -> dict:
    """Safely read a JSON file and return a dict (or {} on missing/invalid data)."""
    if not path.exists():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def load_all_market_data(auto_refresh: bool = False) -> dict[str, dict]:
    """Load all JSON indicator files from Parsed_Data/ with consistent keys."""
    if auto_refresh:
        run_all_parsers()

    parsed_dir = Path(Parsed_Data.DIR)
    file_cache: dict[str, dict] = {}
    data: dict[str, dict] = {}

    for key, filename in JSON_FILE_MAP.items():
        if filename not in file_cache:
            file_cache[filename] = _load_json_dict(parsed_dir / filename)
        data[key] = file_cache[filename]

    return data