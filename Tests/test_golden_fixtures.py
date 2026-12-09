#!/usr/bin/env python3
"""
Tests/test_golden_fixtures.py

Golden-fixture edge-case tests for S&P 500 multi-timeframe RSI signals,
noise suppression, and data status guardrails.
"""

from __future__ import annotations

import unittest

from Code_Modules.Logic.ticker_rsi_signals import enrich_ticker_row, evaluate_signal_quality


class TestGoldenFixtures(unittest.TestCase):
    def setUp(self) -> None:
        self.spy_rsi = {"14d": 43.6, "20d": 45.1, "50d": 49.8, "200d": 53.2}

    def test_golden_acute_washout_vs_spy(self) -> None:
        row = {
            "Ticker": "AAPL",
            "Sector": "Information Technology",
            "Close": 228.50,
            "Data_Status": "OK",
            "Bars_Available": 400,
            "RSI 14d": 12.3,
            "vs SPY": -31.3,
            "RSI 20d": 21.4,
            "vs SPY 20d": -23.7,
            "RSI 50d": 38.6,
            "vs SPY 50d": -11.2,
            "RSI 200d": 51.9,
            "vs SPY 200d": -1.3,
            "RSI_50d_prev": 39.2,
            "RSI_200d_prev": 52.0,
            "Spread_14_50": -26.3,
            "Spread_50_200": -13.3,
            "Spread_50_200_Slope_5d": -0.6,
            "Slope_50d_5d": -1.8,
            "Accel_14d_3d": -0.4,
            "Slope_200d_10d": 0.1,
            "Days_In_Current_Regime": 14,
        }
        enriched = enrich_ticker_row(row, spy_rsi=self.spy_rsi)
        self.assertEqual(enriched["Signal_Tag"], "Pullback in Uptrend")
        self.assertTrue(bool(enriched.get("Signal_Summary")))
        self.assertTrue(bool(enriched.get("Signal_Action")))

    def test_golden_single_shock_14d_spike(self) -> None:
        row = {
            "Ticker": "SHCK",
            "Sector": "Health Care",
            "Close": 95.0,
            "Data_Status": "OK",
            "Bars_Available": 400,
            "RSI 14d": 76.5,
            "vs SPY": 32.9,
            "RSI 20d": 50.2,
            "vs SPY 20d": 5.1,
            "RSI 50d": 49.0,
            "vs SPY 50d": -0.8,
            "RSI 200d": 49.5,
            "vs SPY 200d": -3.7,
            "Spread_50_200": -0.5,
            "Slope_50d_5d": 0.2,
            "Intercept_Event": "None",
        }
        quality, reason = evaluate_signal_quality(row)
        self.assertEqual(quality, "Superficial / Noise")
        self.assertTrue(len(reason) > 0)

    def test_golden_partial_history_under_250_bars(self) -> None:
        row = {
            "Ticker": "NEWC",
            "Sector": "Industrials",
            "Close": 64.0,
            "Data_Status": "Partial_History",
            "Bars_Available": 140,
            "RSI 14d": 55.0,
            "RSI 20d": 54.0,
            "RSI 50d": 52.0,
            "RSI 200d": None,
            "Spread_50_200": None,
            "Slope_50d_5d": 0.4,
            "Intercept_Event": "None",
        }
        quality, reason = evaluate_signal_quality(row)
        self.assertEqual(quality, "Superficial / Noise")
        self.assertTrue(len(reason) > 0)


if __name__ == "__main__":
    unittest.main()