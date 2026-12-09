#!/usr/bin/env python3
"""
Code_Modules/Logic/architecture_spec.py

Architectural vision, module responsibilities, and v1.1 contract constants
for the S&P 500 Multi-Timeframe Ticker RSI & Signal Engine.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleSpec:
    layer: str
    path: str
    scope: str
    outputs: tuple[str, ...]


RSI_HORIZONS: tuple[str, ...] = ("14d", "20d", "50d", "200d")
VS_SPY_COLUMNS: tuple[str, ...] = ("vs SPY", "vs SPY 20d", "vs SPY 50d", "vs SPY 200d")

ARCHITECTURE_MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        layer="Data Pipeline",
        path="Code_Modules/Data/sp500_rsi_pipeline.py",
        scope=(
            "Fetch ~350-400 bars of Adjusted Close for S&P 500 constituents "
            "and SPY, compute 14d/20d/50d/200d Wilder RSI, verify vs SPY "
            "spreads (+/- 0.1), track coverage/status, and write v1.1 JSON atomically."
        ),
        outputs=("Parsed_Data/sp500_rsi.json",),
    ),
    ModuleSpec(
        layer="Signal Definitions",
        path="Code_Modules/Logic/rsi_signal_definitions.py",
        scope=(
            "Single source of truth for Signal_Tag, Intercept_Event, level "
            "rules, vs SPY zones, Signal_Quality tiers, ignore rules, and tooltips."
        ),
        outputs=("SIGNAL_DEFINITIONS", "INTERCEPT_DEFINITIONS", "COLUMN_TOOLTIPS"),
    ),
    ModuleSpec(
        layer="Signal Engine",
        path="Code_Modules/Logic/ticker_rsi_signals.py",
        scope=(
            "Evaluate individual constituent RSI records for composite states, "
            "50d/200d/20d/14d intercepts, slopes/acceleration, breadth alignment, "
            "divergence flags, quality tiers, and Ignored_Reason."
        ),
        outputs=("enrich_ticker_row", "enrich_universe_rows"),
    ),
    ModuleSpec(
        layer="Dashboard & UI",
        path="Code_Modules/UI/",
        scope=(
            "Render constituent table with tooltips & quality filter, Ticker "
            "Signal Inspector, sector heatmap, diffusion metrics, and Signal Guide."
        ),
        outputs=("dashboard.py", "gates.py"),
    ),
    ModuleSpec(
        layer="Tests",
        path="Tests/",
        scope=(
            "Deterministic unit and golden-fixture tests for vs SPY math, "
            "crossover boundaries, chop traps, and Signal_Quality tiers."
        ),
        outputs=("test_vs_spy_math", "test_intercepts_and_noise"),
    ),
)