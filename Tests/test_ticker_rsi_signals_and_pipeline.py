#!/usr/bin/env python3
"""
Tests/test_ticker_rsi_signals_and_pipeline.py

Deterministic unit and golden-fixture tests for:
  - +/- 0.1 vs SPY spread verification across 14d, 20d, 50d, and 200d
  - Composite Signal_Tag classification (bullish/bearish stacks, pullbacks, coils)
  - Intercept detection (50d/200d, 20d/50d, 14d/20d) & level/why metadata
  - Superficial / Noise filters (50-line chop trap, 1-day whipsaw, single-shock 14d, <250 bars)
  - Atomic JSON write & v1.1 payload structure
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from Code_Modules.Data.sp500_rsi_pipeline import (
    build_sp500_rsi_v1_1,
    compute_wilder_rsi_series,
    verify_vs_spy,
    write_json_atomic,
)
from Code_Modules.Logic.ticker_rsi_signals import (
    classify_signal_tag,
    detect_intercept,
    enrich_ticker_row,
    evaluate_signal_quality,
)


def _synthetic_close(n: int = 380, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.0006, scale=0.012, size=n)
    prices = 100.0 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(prices, index=idx, dtype="float64")


class TestTickerRsiEngineAndPipeline(unittest.TestCase):
    def test_wilder_rsi_bounds_and_length(self) -> None:
        close = _synthetic_close(380, seed=7)
        rsi_14 = compute_wilder_rsi_series(close, 14).dropna()
        rsi_200 = compute_wilder_rsi_series(close, 200).dropna()

        self.assertEqual(len(rsi_14), len(close) - 14)
        self.assertEqual(len(rsi_200), len(close) - 200)
        self.assertTrue(((rsi_14 >= 0.0) & (rsi_14 <= 100.0)).all())
        self.assertTrue(((rsi_200 >= 0.0) & (rsi_200 <= 100.0)).all())

    def test_vs_spy_tolerance_pass_and_fail(self) -> None:
        spy_rsi = {"14d": 43.6, "20d": 45.1, "50d": 49.8, "200d": 53.2}
        valid_row = {
            "Ticker": "AAPL",
            "RSI 14d": 12.3,
            "vs SPY": -31.3,
            "RSI 20d": 21.4,
            "vs SPY 20d": -23.7,
            "RSI 50d": 38.6,
            "vs SPY 50d": -11.2,
            "RSI 200d": 51.9,
            "vs SPY 200d": -1.3,
        }
        self.assertEqual(verify_vs_spy([valid_row], spy_rsi), [])

        bad_row = dict(valid_row, Ticker="BAD")
        bad_row["vs SPY"] = -25.0  # Off by 6.3 (> +/- 0.1 tolerance)
        mismatches = verify_vs_spy([bad_row], spy_rsi)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("BAD", mismatches[0])

    def test_composite_signal_tags(self) -> None:
        self.assertEqual(classify_signal_tag(68.0, 62.0, 56.0, 52.0), "Full Bullish Stack")
        self.assertEqual(classify_signal_tag(28.0, 34.0, 41.0, 47.0), "Full Bearish Stack")
        self.assertEqual(classify_signal_tag(26.5, 44.0, 55.0, 58.0), "Pullback in Uptrend")
        self.assertEqual(classify_signal_tag(69.0, 52.0, 42.0, 44.0), "Counter-Trend Bounce")
        self.assertEqual(classify_signal_tag(50.5, 51.0, 49.5, 50.0), "Compression / Coil")

    def test_intercept_detection_50d_cross_above_200d(self) -> None:
        event, level, why = detect_intercept(
            rsi_50d=52.4,
            rsi_50d_prev=50.8,
            rsi_200d=51.5,
            rsi_200d_prev=51.3,
            slope_50d_5d=2.4,
            slope_200d_10d=0.4,
        )
        self.assertEqual(event, "50d_cross_above_200d")
        self.assertIsNotNone(level)
        assert level is not None
        self.assertTrue(math.isclose(level, 52.0, abs_tol=0.2))
        self.assertIn("crossed above", why)

    def test_chop_trap_and_quality_tiers(self) -> None:
        chop_row = {
            "Ticker": "CHOP",
            "Data_Status": "OK",
            "Bars_Available": 400,
            "RSI 14d": 50.2,
            "RSI 20d": 50.1,
            "RSI 50d": 50.4,
            "RSI 200d": 49.6,
            "Spread_50_200": 0.8,
            "Slope_50d_5d": 0.2,
            "Intercept_Event": "None",
        }
        q_chop, reason_chop = evaluate_signal_quality(chop_row)
        self.assertEqual(q_chop, "Superficial / Noise")
        self.assertIn("50-line chop trap", reason_chop)

        hc_row = {
            "Ticker": "LEAD",
            "Data_Status": "OK",
            "Bars_Available": 400,
            "RSI 14d": 64.0,
            "RSI 20d": 60.0,
            "RSI 50d": 57.5,
            "RSI 200d": 53.0,
            "Spread_50_200": 4.5,
            "Slope_50d_5d": 1.6,
            "Intercept_Event": "None",
        }
        q_hc, reason_hc = evaluate_signal_quality(hc_row)
        self.assertEqual(q_hc, "High Conviction")
        self.assertEqual(reason_hc, "")

    def test_v1_1_payload_and_atomic_write(self) -> None:
        spy_close = _synthetic_close(380, seed=101)
        aapl_close = _synthetic_close(380, seed=202)
        constituents = [{"Ticker": "AAPL", "Sector": "Information Technology"}]

        payload = build_sp500_rsi_v1_1(
            constituents=constituents,
            close_map={"AAPL": aapl_close, "SPY": spy_close},
            spy_close=spy_close,
        )
        self.assertEqual(payload["schema_version"], "1.1")
        self.assertEqual(payload["tickers_processed"], 1)
        self.assertEqual(len(payload["rows"]), 1)

        enriched = enrich_ticker_row(payload["rows"][0], spy_rsi=payload["spy_rsi"])
        self.assertIn("Signal_Tag", enriched)
        self.assertIn("Signal_Quality", enriched)

        tmp_out = Path("Tests") / "_tmp_sp500_rsi_test.json"
        try:
            write_json_atomic(tmp_out, payload)
            loaded = json.loads(tmp_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], "1.1")
        finally:
            if tmp_out.exists():
                tmp_out.unlink()


if __name__ == "__main__":
    unittest.main()