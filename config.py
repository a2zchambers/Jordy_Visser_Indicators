#!/usr/bin/env python3
"""
config.py — All constants, rules, indicators, and generated lists
for the Visser Decision Tree.

Import anywhere:  from config import BUY_LIST, BAA_RED_BPS, score_cp, ...
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

# Safe root resolution handling both script runs and interactive environments
try:
    ROOT_DIR = Path(__file__).resolve().parent
except NameError:
    ROOT_DIR = Path.cwd()

# Backward compatibility alias
BASE_DIR = ROOT_DIR


# ═══════════════════════════════════════════════════════════════
# 1. PARSERS & DATA PATHS
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Parsers:
    DIR: Path = ROOT_DIR / "parsers"
    FACTOR_V: Path = DIR / "Factor_V.py"
    VIX6M: Path = DIR / "parse_vix6m.py"
    LSTA_TS: Path = DIR / "parse_lsta_timeseries.py"
    LSTA_LOAN: Path = DIR / "parse_lsta_loan.py"
    BAA10Y: Path = DIR / "parse_baa10y.py"
    EMPSIT: Path = DIR / "parse_empsit.py"
    STOCK_RSI_14D: Path = DIR / "Individual_Stock_RSI.py"
    STOCK_RSI_20D: Path = DIR / "Individual_Stock_RSI_20d.py"
    STOCK_RSI_50D: Path = DIR / "Individual_Stock_RSI_50d.py"
    STOCK_RSI_200D: Path = DIR / "Individual_Stock_RSI_200d.py"
    SP500_MARGIN: Path = DIR / "sp500_margin.py"
    BREADTH_RSI: Path = DIR / "breadth_rsi.py"
    BREADTH_RSI_14D: Path = DIR / "breadth_rsi_14d.py"
    BREADTH_RSI_20D: Path = DIR / "breadth_rsi_20d.py"
    BREADTH_RSI_50D: Path = DIR / "breadth_rsi_50d.py"

    @classmethod
    def all_scripts(cls) -> list[Path]:
        if not cls.DIR.exists():
            return []
        return sorted(cls.DIR.glob("*.py"))


@dataclass(frozen=True)
class Parsed_Data:
    DIR: Path = ROOT_DIR / "Parsed_Data"
    EMPSIT: Path = DIR / "empsit_data.json"
    BAA10Y: Path = DIR / "baa10y_data.json"
    LSTA_LOAN: Path = DIR / "lsta_loan_data.json"
    LSTA_TS: Path = DIR / "lsta_timeseries.json"
    VIX6M: Path = DIR / "vix6m_data.json"
    QMJ: Path = DIR / "qmj_data.json"
    MARGIN: Path = DIR / "sp500_margin.json"
    BREADTH_200D: Path = DIR / "breadth_rsi.json"
    BREADTH_14D: Path = DIR / "breadth_rsi_14d.json"
    BREADTH_20D: Path = DIR / "breadth_rsi_20d.json"
    BREADTH_50D: Path = DIR / "breadth_rsi_50d.json"
    SP500_RSI_14D: Path = DIR / "sp500_rsi.json"
    SP500_RSI_20D: Path = DIR / "sp500_rsi_20d.json"
    SP500_RSI_50D: Path = DIR / "sp500_rsi_50d.json"
    SP500_RSI_200D: Path = DIR / "sp500_rsi_200d.json"
    FUNDAMENTALS_CACHE: Path = DIR / "fundamentals_cache.json"

    @property
    def BREADTH(self) -> Path:
        return self.BREADTH_200D

    @property
    def SP500_RSI(self) -> Path:
        return self.SP500_RSI_14D

    @classmethod
    def get(cls, name: str) -> Path:
        filename = name if name.endswith(".json") else f"{name}.json"
        return cls.DIR / filename

    @classmethod
    def ensure_dir(cls) -> None:
        cls.DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Source_Data:
    DIR: Path = ROOT_DIR / "Source_Data"
    CONSTITUENTS: Path = DIR / "sp500_constituents.csv"
    LSTA_PDF: Path = DIR / "download.pdf"
    QMJ: Path = DIR / "Quality Minus Junk Factors Monthly.xlsx"
    VME: Path = DIR / "Value and Momentum Everywhere Factors Monthly.xlsx"
    BAB: Path = DIR / "Betting_Against_Beta_Equity_Factors_Monthly.xlsx"

    @classmethod
    def validate(cls) -> list[str]:
        """Returns a list of missing source files, if any."""
        required = [
            cls.CONSTITUENTS,
            cls.LSTA_PDF,
            cls.QMJ,
            cls.VME,
            cls.BAB,
        ]
        return [f.name for f in required if not f.exists()]


# ═══════════════════════════════════════════════════════════════
# 2. MODULE-LEVEL FILE ALIASES & LOGGING CONFIGURATION
# ═══════════════════════════════════════════════════════════════

EMPSIT_FILE = Parsed_Data.EMPSIT
BAA10Y_FILE = Parsed_Data.BAA10Y
LSTA_LOAN_FILE = Parsed_Data.LSTA_LOAN
LSTA_TS_FILE = Parsed_Data.LSTA_TS
VIX6M_FILE = Parsed_Data.VIX6M
MARGIN_FILE = Parsed_Data.MARGIN
BREADTH_FILE = Parsed_Data.BREADTH_200D
BREADTH_14D_FILE = Parsed_Data.BREADTH_14D
BREADTH_20D_FILE = Parsed_Data.BREADTH_20D
BREADTH_50D_FILE = Parsed_Data.BREADTH_50D
SP500_RSI_FILE = Parsed_Data.SP500_RSI_14D
SP500_RSI_20D_FILE = Parsed_Data.SP500_RSI_20D
SP500_RSI_50D_FILE = Parsed_Data.SP500_RSI_50D
SP500_RSI_200D_FILE = Parsed_Data.SP500_RSI_200D

BAB_FILE = Source_Data.BAB
VME_FILE = Source_Data.VME
QMJ_FILE = Source_Data.QMJ
CONSTITUENTS_FILE = Source_Data.CONSTITUENTS

LOG_FILE = ROOT_DIR / "daily_log.csv"
POSITION_FILE = ROOT_DIR / "position.csv"
HEADERS = [
    "date", "baas", "claims", "sp_yoy", "margins",
    "cp5", "cp6", "cp7", "cp8", "cp9", "cp10",
    "confluence", "score", "size", "regime", "notes",
]


# ═══════════════════════════════════════════════════════════════
# 3. UNIVERSE DEFINITION
# ═══════════════════════════════════════════════════════════════

AI_LEVELS = {"none": 0, "low": 1, "med": 2, "high": 3}

AI_EXPOSURE_MAP = {
    "Semiconductors": "high",
    "Semiconductor Equipment": "high",
    "Computer Hardware": "high",
    "Electrical Equipment": "high",
    "Electronic Components": "high",
    "Data Storage": "high",
    "Industrial Machinery": "med",
    "Specialty Industrial Machinery": "med",
    "Renewable Energy": "med",
    "Software - Infrastructure": "med",
    "Internet Content & Information": "med",
    "Communications Equipment": "med",
    "Consumer Electronics": "med",
    "Data Center REITs": "med",
    "Batteries, Energy & Automotive": "med",
    "Software - Application": "low",
    "IT Services": "low",
    "Technology Distributors": "low",
    "Aerospace & Defense": "low",
    "Auto Manufacturers": "low",
    "Construction & Engineering": "low",
    "Industrial Conglomerates": "low",
    "Engineering & Services": "low",
    "Biotechnology": "low",
    "Health Care Equipment": "low",
    "Multi-Sector": "low",
    "Interactive Media & Services": "low",
    "Data & Media": "low",
}

AI_EXPOSURE_OVERRIDES = {
    "NVDA": "high",
    "TSM": "high",
    "MU": "high",
    "VST": "high",
    "CEG": "high",
    "ANET": "high",
    "SMCI": "high",
    "VRT": "high",
    "PWR": "high",
    "GEV": "med",
    "MPWR": "high",
    "COHR": "high",
    "LITE": "high",
}

FORCE_BUY = ["ANET", "SMCI", "VRT", "MPWR", "PWR"]
FORCE_AVOID = ["BRK.B", "BRKA", "BAC", "JPM", "WFC", "V", "MA", "XOM", "CVX", "COP", "OXY"]
EXCLUDE_TICKERS = ["BRK.B", "BRKA"]

BUY_LIST: list[str] = list(FORCE_BUY)
AVOID_LIST: list[str] = list(FORCE_AVOID)
TOTAL_TICKERS: int = 500

SECTOR_ORDER = [
    "Information Technology",
    "Communication Services",
    "Industrials",
    "Consumer Discretionary",
    "Financials",
    "Utilities",
    "Real Estate",
    "Health Care",
    "Consumer Staples",
    "Energy",
    "Materials",
]


# ═══════════════════════════════════════════════════════════════
# 4. CLASSIFICATION RULES (Stages 1–3)
# ═══════════════════════════════════════════════════════════════

BUY_MIN_AI = "med"

BOND_HEAVY_DE = 150
BOND_HEAVY_MCAP_B = 50
BOND_MODERATE_DE = 100

MARGIN_COMPRESS_MIN = 0.10
MARGIN_COMPRESS_GROWTH = 0.0
MARGIN_EXPAND_MIN = 0.15
MARGIN_EXPAND_GROWTH = 0.05


# ═══════════════════════════════════════════════════════════════
# 5. REGIME RULES (Stage 4)
# ═══════════════════════════════════════════════════════════════

STRESS_THRESHOLDS = {
    "baa_high_bps": 600,
    "baa_med_bps": 550,
    "vix6m_high": 30,
    "vix6m_med": 25,
    "lsta_falling": True,
    "qmj_inverted": True,
    "breadth_high": 75,
}

REGIME_BOUNDARIES = [
    (4, "high_stress"),
    (2, "elevated"),
    (1, "cautious"),
    (0, "risk_on"),
]

REGIME_MODIFIERS = {
    "risk_on": {
        "min_ai": "med",
        "allow_moderate_bonds": True,
        "require_expanding_margin": False,
        "size_multiplier": 1.00,
    },
    "cautious": {
        "min_ai": "med",
        "allow_moderate_bonds": True,
        "require_expanding_margin": False,
        "size_multiplier": 0.85,
    },
    "elevated": {
        "min_ai": "high",
        "allow_moderate_bonds": False,
        "require_expanding_margin": True,
        "size_multiplier": 0.70,
    },
    "high_stress": {
        "min_ai": "high",
        "allow_moderate_bonds": False,
        "require_expanding_margin": True,
        "size_multiplier": 0.50,
    },
}

FACTOR_V_REGIMES = {
    "Normalized": {
        "baa_red_bps": 600,
        "min_size_pct": 25,
    },
    "Elevated": {
        "baa_red_bps": 550,
        "min_size_pct": 35,
    },
}


# ═══════════════════════════════════════════════════════════════
# 6–17. GATE THRESHOLDS, PHASES, RSI, VOLATILITY, DXY, EXIT & CACHE
# ═══════════════════════════════════════════════════════════════

MAG7_MIN_PCT = 50
BAA_RED_BPS = 600
CLAIMS_RED_WEEKS = 3

GATE1_CHECKS = [
    {"key": "baas", "label": "BAA Spread", "red_fn": lambda v: v is not None and float(v) > BAA_RED_BPS},
    {"key": "claims", "label": "Jobless Claims", "red_fn": lambda v: v == "Rising 3+ weeks"},
    {"key": "sp_yoy", "label": "S&P 500 YoY", "red_fn": lambda v: v == "Negative"},
    {"key": "margins", "label": "S&P Margins", "red_fn": lambda v: v == "Declining 3+ months"},
]

SCORE_WEIGHT_DAYS = 3
SCORE_HALF_DAYS = 14
EXTREME_MULTIPLIER = 1.5
EXTREME_Z = 2.0

SIZE_THRESHOLDS = [
    (5.0, 100),
    (4.0, 85),
    (3.0, 70),
    (2.0, 50),
    (1.0, 25),
]
MIN_SIZE_PCT = 25

CONFLUENCE_WINDOW_H = 48
CONFLUENCE_BONUS = 1.0

GATE2_CHECKPOINTS = [
    {"id": "cp5", "label": "Inverted Quality (QMJ)", "source": "AQR / JSON"},
    {"id": "cp6", "label": "Breadth RSI < 25", "source": "Yahoo / JSON"},
    {"id": "cp7", "label": "Factor V falling from highs", "source": "AQR / JSON"},
    {"id": "cp8", "label": "Leveraged Loan rally", "source": "Morningstar / JSON"},
    {"id": "cp9", "label": "VIX Skew (6th mo)", "source": "CBOE / JSON"},
    {"id": "cp10", "label": "Momentum RSI W+M > 70", "source": "Yahoo (auto)"},
]

PHASE_ENTRY_DAYS = 14
PHASE_ROTATION_DAYS = 45

RSI_PERIOD_DAILY = 14
RSI_PERIOD_WEEKLY = 14
RSI_PERIOD_MONTHLY = 6

BREADTH_RSI_BUY = 25
BREADTH_RSI_SCALE = 40
BREADTH_RSI_HOLD = 60
BREADTH_RSI_TRIM = 75
BREADTH_RSI_REDUCE = 85

MOMENTUM_RSI_EXTREME = 70

VIX_HIGH = 25
VIX6M_LOOKBACK_DAYS = 183
DXY_MA_PERIOD = 20

ENTRY_ANCHOR = "200d MA"
ENTRY_TOLERANCE_PCT = 2
COPPER_CAP_PCT = 70

EXIT_RULES = {
    "thesis_broken": {
        "description": "Any Gate 1 checkpoint RED for 3+ consecutive days",
        "action": "EXIT within 24h",
        "days_threshold": 3,
    },
    "mechanical_stop": {
        "description": "20d < 50d AND 200d turning down",
        "action": "EXIT 100%",
    },
    "partial_stop": {
        "description": "20d < 50d (200d still up)",
        "action": "REDUCE 50%",
    },
}

NOT_EXIT_TRIGGERS = [
    "Bad Monday?",
    "Factor V new high?",
    "Breadth RSI < 25?",
    "VIX spike, Gate 1 green?",
]

STALE_BREADTH_H = 24
STALE_BLOOMBERG_H = 48
STALE_SP500_RSI_H = 24
STALE_FUNDAMENTALS_H = 24
STALE_EMPSIT_H = 48
STALE_BAA10Y_H = 24
STALE_VIX6M_H = 24
STALE_LSTA_H = 48

TTL_VIX = 3600
TTL_TICKERS = 900
TTL_HISTORY = 3600
TTL_MARGIN = 86400
TTL_JSON_DATA = 86400
TTL_FUNDAMENTALS = 86400

CHART_HEIGHT = 400
BUY_COLOR = "#2e7d32"
AVOID_COLOR = "#c62828"
WATCH_COLOR = "#f9a825"
NEUTRAL_COLOR = "#757575"
SPY_MA_COLOR = "gray"


def _extract_vix6m_latest(data: dict) -> float | None:
    if not isinstance(data, dict):
        return None
    obs = data.get("observations")
    if isinstance(obs, list) and obs:
        try:
            raw_v = float(obs[-1]["value"])
            return raw_v * 100.0 if raw_v < 25.0 else raw_v
        except (KeyError, TypeError, ValueError):
            pass
    summary = data.get("summary")
    if isinstance(summary, dict) and summary.get("latest_close") is not None:
        try:
            return float(summary["latest_close"])
        except (TypeError, ValueError):
            pass
    return None


# ═══════════════════════════════════════════════════════════════
# 18. THE 10 INDICATORS (CP1–CP10)
# ═══════════════════════════════════════════════════════════════

INDICATORS = [
    {
        "id": "cp1",
        "name": "BAA Spread",
        "gate": 1,
        "type": "veto",
        "source_file": "baa10y_data.json",
        "source": "FRED (BAA10Y)",
        "unit": "bps",
        "red_rule": "> 600 bps",
        "green_rule": "< 600 bps",
        "extract_fn": lambda data: float(data["observations"][-1]["value"]) * 100.0,
        "stale_hours": 24,
        "description": (
            "Credit spread between Baa corporate bonds and 10Y Treasury. "
            "Widening = credit stress. >600 bps = credit market in distress."
        ),
    },
    {
        "id": "cp2",
        "name": "Initial Jobless Claims",
        "gate": 1,
        "type": "veto",
        "source_file": "empsit_data.json",
        "source": "BLS (Employment Situation)",
        "unit": "trend",
        "red_rule": "Rising 3+ consecutive weeks",
        "green_rule": "Flat or declining",
        "extract_fn": lambda data: data.get("claims_trend", "Flat/Down") if isinstance(data, dict) else "Flat/Down",
        "stale_hours": 168,
        "description": (
            "Weekly initial jobless claims. 3+ weeks of rising = labor market "
            "deteriorating. Leading indicator of recession."
        ),
    },
    {
        "id": "cp3",
        "name": "S&P 500 YoY Return",
        "gate": 1,
        "type": "veto",
        "source_file": None,
        "source": "Yahoo Finance (SPY)",
        "unit": "%",
        "red_rule": "Negative (SPY down YoY)",
        "green_rule": "Positive",
        "extract_fn": lambda data: data,
        "stale_hours": 24,
        "description": (
            "S&P 500 1-year total return. Negative = bear market. "
            "Framework not designed for bear markets."
        ),
    },
    {
        "id": "cp4",
        "name": "S&P 500 Profit Margins",
        "gate": 1,
        "type": "veto",
        "source_file": "sp500_margin.json",
        "source": "EDGAR (aggregate TTM)",
        "unit": "%",
        "red_rule": "Declining 3+ consecutive months",
        "green_rule": "Stable or rising",
        "extract_fn": lambda data: data.get("signal", "Rising") if isinstance(data, dict) else "Rising",
        "stale_hours": 720,
        "description": (
            "Aggregate S&P 500 operating margin (TTM). Declining 3+ months = "
            "earnings compression. Watch for mean reversion if >20%."
        ),
    },
    {
        "id": "cp5",
        "name": "Inverted Quality (QMJ)",
        "gate": 2,
        "type": "score",
        "source_file": "qmj_data.json",
        "source": "AQR Quality Minus Junk Factors",
        "unit": "signal",
        "red_rule": "Quality underperforming Junk (inverted)",
        "green_rule": "Quality leading or flat",
        "extract_fn": lambda data: data.get("latest_signal", "normal") if isinstance(data, dict) else "normal",
        "stale_hours": 720,
        "description": (
            "Quality Minus Junk factor. Inversion (junk beating quality) = "
            "risk appetite high, late-cycle signal."
        ),
    },
    {
        "id": "cp6",
        "name": "Breadth RSI",
        "gate": 2,
        "type": "score",
        "source_file": "breadth_rsi.json",
        "source": "Yahoo Finance (S&P 500 constituents)",
        "unit": "RSI (0-100)",
        "red_rule": "> 85 (extremely stretched)",
        "green_rule": "< 25 (oversold = strong buy)",
        "extract_fn": lambda data: data.get("breadth_rsi", 50) if isinstance(data, dict) else 50,
        "stale_hours": 24,
        "description": (
            "RSI of the % of S&P 500 stocks above their 200-day MA. "
            "<25 = capitulation (buy), >85 = euphoria (sell)."
        ),
    },
    {
        "id": "cp7",
        "name": "Factor V",
        "gate": 2,
        "type": "score",
        "source_file": "qmj_data.json",
        "source": "AQR (Momentum + Value + Quality + BAB) / 4",
        "unit": "index level",
        "red_rule": "Rising from lows (value/momentum recovering = risk-off)",
        "green_rule": "Falling from highs (growth/momentum leading = risk-on)",
        "extract_fn": lambda data: data.get("factor_v_trend", "flat") if isinstance(data, dict) else "flat",
        "stale_hours": 720,
        "description": (
            "Composite of Momentum, Value, Quality, and BAB. "
            "Falling from highs = growth stocks leading, late-cycle momentum."
        ),
    },
    {
        "id": "cp8",
        "name": "Leveraged Loan Index (LSTA)",
        "gate": 2,
        "type": "score",
        "source_file": "lsta_timeseries.json",
        "source": "Morningstar (LSTA US Leveraged Loan TR)",
        "unit": "index level",
        "red_rule": "Falling (credit stress building)",
        "green_rule": "Rising (credit markets comfortable)",
        "extract_fn": lambda data: _lsta_trend(data) if isinstance(data, dict) else "flat",
        "stale_hours": 48,
        "description": (
            "Morningstar LSTA US Leveraged Loan TR Index. Rising = credit "
            "markets comfortable. Falling = credit stress building."
        ),
    },
    {
        "id": "cp9",
        "name": "VIX Skew (6-Month)",
        "gate": 2,
        "type": "score",
        "source_file": "vix6m_data.json",
        "source": "CBOE (VIX6M)",
        "unit": "volatility index",
        "red_rule": "> 30 (high expected 6-mo vol)",
        "green_rule": "< 20 (low expected vol, complacent)",
        "extract_fn": _extract_vix6m_latest,
        "stale_hours": 24,
        "description": (
            "CBOE 6-Month Volatility Index. >30 = market bracing for stress. "
            "Rising while VIX flat = forward-looking fear."
        ),
    },
    {
        "id": "cp10",
        "name": "Momentum RSI (Weekly + Monthly)",
        "gate": 2,
        "type": "score",
        "source_file": None,
        "source": "Yahoo Finance (per-ticker RSI)",
        "unit": "RSI (0-100)",
        "red_rule": "Weekly AND Monthly RSI both > 70",
        "green_rule": "Either < 70",
        "extract_fn": lambda data: data,
        "stale_hours": 24,
        "description": (
            "Weekly + Monthly RSI of individual tickers. Both >70 = momentum "
            "stretched, 12-month underperformance risk."
        ),
    },
]

INDICATOR_MAP = {ind["id"]: ind for ind in INDICATORS}
GATE1_IDS = [ind["id"] for ind in INDICATORS if ind["gate"] == 1]
GATE2_IDS = [ind["id"] for ind in INDICATORS if ind["gate"] == 2]


def generate_universe() -> dict:
    """Fallback generator for universe and S&P RSI data if app.py expects it."""
    return {
        "full_df": pd.DataFrame(),
        "spy_rsi": None,
    }


# ═══════════════════════════════════════════════════════════════
# 19. HELPER FUNCTIONS (pure, no I/O)
# ═══════════════════════════════════════════════════════════════

def _to_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
        return None if pd.isna(num) else num
    except (TypeError, ValueError):
        return None


def _get_ai_exposure(ticker: str, sub_industry: str) -> str:
    if ticker in AI_EXPOSURE_OVERRIDES:
        return AI_EXPOSURE_OVERRIDES[ticker]
    return AI_EXPOSURE_MAP.get(sub_industry, "none")


def _classify_bond(debt_to_equity, market_cap_b: float) -> str:
    if debt_to_equity is None or market_cap_b is None:
        return "unknown"
    if debt_to_equity > BOND_HEAVY_DE and market_cap_b > BOND_HEAVY_MCAP_B:
        return "heavy"
    if debt_to_equity > BOND_MODERATE_DE:
        return "moderate"
    return "none"


def _classify_margin(op_margin, rev_growth) -> str:
    if op_margin is None or rev_growth is None:
        return "unknown"
    if op_margin < MARGIN_COMPRESS_MIN and rev_growth < MARGIN_COMPRESS_GROWTH:
        return "compressing"
    if op_margin > MARGIN_EXPAND_MIN and rev_growth > MARGIN_EXPAND_GROWTH:
        return "expanding"
    return "flat"


def _lsta_trend(data: dict) -> str:
    obs = data.get("observations", []) if isinstance(data, dict) else []
    if len(obs) < 20:
        return "flat"
    start_val = _to_float(obs[-20].get("value")) if isinstance(obs[-20], dict) else None
    end_val = _to_float(obs[-1].get("value")) if isinstance(obs[-1], dict) else None
    if start_val is None or end_val is None or start_val == 0:
        return "flat"
    if end_val > start_val * 1.01:
        return "rising"
    if end_val < start_val * 0.99:
        return "falling"
    return "flat"


def get_regime(indicators: dict) -> dict:
    """Derive current market regime from indicators."""
    baa = _to_float(indicators.get("baa_bps")) if isinstance(indicators, dict) else None
    vix6m = _to_float(indicators.get("vix6m")) if isinstance(indicators, dict) else None
    lsta = indicators.get("lsta_trend", "flat") if isinstance(indicators, dict) else "flat"
    qmj = indicators.get("qmj_signal", "normal") if isinstance(indicators, dict) else "normal"
    breadth = _to_float(indicators.get("breadth_rsi")) if isinstance(indicators, dict) else None

    baa_val = baa if baa is not None else 500.0
    vix6m_val = vix6m if vix6m is not None else 20.0
    breadth_val = breadth if breadth is not None else 50.0

    score = 0
    if baa_val > STRESS_THRESHOLDS["baa_high_bps"]:
        score += 2
    elif baa_val > STRESS_THRESHOLDS["baa_med_bps"]:
        score += 1

    if vix6m_val > STRESS_THRESHOLDS["vix6m_high"]:
        score += 2
    elif vix6m_val > STRESS_THRESHOLDS["vix6m_med"]:
        score += 1

    if lsta == "falling" and STRESS_THRESHOLDS["lsta_falling"]:
        score += 1
    if qmj == "inverted" and STRESS_THRESHOLDS["qmj_inverted"]:
        score += 1
    if breadth_val > STRESS_THRESHOLDS["breadth_high"]:
        score += 1

    regime_name = "risk_on"
    for threshold, name in REGIME_BOUNDARIES:
        if score >= threshold:
            regime_name = name
            break

    mods = REGIME_MODIFIERS[regime_name]
    descriptions = {
        "risk_on": "No stress. Full BUY list, standard thresholds.",
        "cautious": "Mild stress. Standard rules, slight size reduction.",
        "elevated": "Multiple stress signals. Tighten to high-AI + expanding margin.",
        "high_stress": "Credit + vol + quality all stressed. Only highest-conviction names.",
    }

    return {
        "regime": regime_name,
        "description": descriptions[regime_name],
        "stress_score": score,
        "modifiers": mods,
    }


def score_cp(state: str, days: int, extreme: bool = False) -> float:
    base = -1.0 if state == "Red" else 0.0 if state == "Yellow" else 1.0
    weight = 1.0 if days <= SCORE_WEIGHT_DAYS else 0.5 if days <= SCORE_HALF_DAYS else 0.0
    s = base * weight
    if extreme:
        s = EXTREME_MULTIPLIER * weight * (1 if base >= 0 else -1)
    return s


def compute_size(raw_score: float) -> int:
    for min_score, size in SIZE_THRESHOLDS:
        if raw_score >= min_score:
            return size
    return 0


def get_phase(entry_date: datetime) -> str:
    days_in = (datetime.now() - entry_date).days
    if days_in <= PHASE_ENTRY_DAYS:
        return "Days 1–14 (Entry)"
    if days_in <= PHASE_ROTATION_DAYS:
        return "Days 15–45 (Rotation)"
    return "Days 46+ (Hold)"


def get_indicator_value(indicator: dict, data) -> tuple:
    """Extract current value and status for a single indicator.

    Returns: (value, status) where status is "red", "green", "yellow", or "unknown"
    """
    try:
        value = indicator["extract_fn"](data)
    except (KeyError, IndexError, TypeError, ValueError):
        return None, "unknown"

    ind_id = indicator["id"]
    if ind_id == "cp1":
        num = _to_float(value)
        if num is None:
            return value, "unknown"
        return num, ("red" if num > BAA_RED_BPS else "green")
    if ind_id == "cp2":
        return value, ("red" if value == "Rising 3+ weeks" else "green")
    if ind_id == "cp3":
        num = _to_float(value)
        if num is None:
            return value, "unknown"
        return num, ("red" if num < 0 else "green")
    if ind_id == "cp4":
        return value, ("red" if "Declining" in str(value) else "green")
    if ind_id == "cp5":
        return value, ("red" if value == "inverted" else "green")
    if ind_id == "cp6":
        num = _to_float(value)
        if num is None:
            return value, "unknown"
        if num < BREADTH_RSI_BUY:
            status = "green"
        elif num > BREADTH_RSI_REDUCE:
            status = "red"
        else:
            status = "yellow"
        return num, status
    if ind_id == "cp7":
        return value, ("green" if value == "falling_from_highs" else "yellow")
    if ind_id == "cp8":
        if value == "rising":
            return value, "green"
        if value == "falling":
            return value, "red"
        return value, "yellow"
    if ind_id == "cp9":
        num = _to_float(value)
        if num is None:
            return value, "unknown"
        if num > STRESS_THRESHOLDS["vix6m_high"]:
            status = "red"
        elif num < 20:
            status = "green"
        else:
            status = "yellow"
        return num, status
    if ind_id == "cp10":
        return value, "yellow"

    return value, "unknown"


def get_all_indicator_statuses(data_sources: dict) -> dict:
    """Get current status for all 10 indicators."""
    ds = data_sources if isinstance(data_sources, dict) else {}
    source_map = {
        "cp1": ds.get("baa10y", {}),
        "cp2": ds.get("empsit", {}),
        "cp3": ds.get("sp_yoy", 0),
        "cp4": ds.get("margin", ds.get("sp500_margin", {})),
        "cp5": ds.get("qmj", ds.get("qmj_data", {})),
        "cp6": ds.get("breadth", ds.get("breadth_rsi", {})),
        "cp7": ds.get("qmj", ds.get("qmj_data", {})),
        "cp8": ds.get("lsta_ts", ds.get("lsta_timeseries", {})),
        "cp9": ds.get("vix6m", {}),
        "cp10": ds.get("momentum_rsi", {}),
    }

    results: dict = {}
    for ind in INDICATORS:
        ind_id = ind["id"]
        data = source_map.get(ind_id, {})
        value, status = get_indicator_value(ind, data)
        results[ind_id] = {
            "name": ind["name"],
            "value": value,
            "status": status,
            "red_rule": ind["red_rule"],
            "green_rule": ind["green_rule"],
            "source": ind["source"],
        }

    gate1_reds = [i for i in GATE1_IDS if results[i]["status"] == "red"]
    results["gate1_passed"] = len(gate1_reds) == 0
    results["gate1_reds"] = gate1_reds

    return results