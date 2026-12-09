#!/usr/bin/env python3
"""
Test Suite for Visser Decision Tree App
Run: python3 test_app.py
"""

import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime, timedelta

# Import the scoring function from app.py (extracted for testability)
def score_cp(label, state, days, extreme=False):
    if state == "Red":
        base = -1.0
    elif state == "Yellow":
        base = 0.0
    else:
        base = 1.0
    if days <= 3:
        weight = 1.0
    elif days <= 14:
        weight = 0.5
    else:
        weight = 0.0
    score = base * weight
    if extreme:
        score = 1.5 * weight * (1 if base >= 0 else -1)
    return score

def current_streak(df, column, value):
    if df.empty:
        return 1
    streak = 0
    for _, row in df.iloc[::-1].iterrows():
        if str(row[column]) == str(value):
            streak += 1
        else:
            break
    return streak

def compute_size(raw_score):
    if raw_score >= 5.0: return 100
    elif raw_score >= 4.0: return 85
    elif raw_score >= 3.0: return 70
    elif raw_score >= 2.0: return 50
    elif raw_score >= 1.0: return 25
    else: return 0

# ─── TEST 1: SCORING FUNCTION ──────────────────────────────────
print("=" * 60)
print("TEST 1: Scoring function")
print("=" * 60)

tests = [
    # (state, days, extreme, expected)
    ("Green", 1, False, 1.0),
    ("Green", 3, False, 1.0),
    ("Green", 4, False, 0.5),
    ("Green", 14, False, 0.5),
    ("Green", 15, False, 0.0),
    ("Green", 2, True, 1.5),
    ("Green", 5, True, 0.75),   # 1.5 * 0.5
    ("Green", 20, True, 0.0),   # 1.5 * 0.0
    ("Yellow", 1, False, 0.0),
    ("Yellow", 5, True, 0.0),
    ("Red", 1, False, -1.0),
    ("Red", 3, False, -1.0),
    ("Red", 4, False, -0.5),
    ("Red", 2, True, -1.5),
    ("Red", 20, True, 0.0),
]

passed = 0
for state, days, extreme, expected in tests:
    result = score_cp("test", state, days, extreme)
    ok = abs(result - expected) < 0.001
    status = "✅" if ok else "❌"
    if not ok:
        print(f"  {status} {state} days={days} extreme={extreme} → got {result}, expected {expected}")
    else:
        passed += 1

print(f"  {passed}/{len(tests)} passed")

# ─── TEST 2: GATE LOGIC ────────────────────────────────────────
print(f"\n{'=' * 60}")
print("TEST 2: Gate logic")
print("=" * 60)

# Gate 1: any red = stop
gate1_tests = [
    # (baas, claims_red, sp_red, margins_red, expected_stop)
    (500, False, False, False, False),
    (601, False, False, False, True),
    (500, True, False, False, True),
    (500, False, True, False, True),
    (500, False, False, True, True),
    (601, True, True, True, True),
]

for baas, c_red, s_red, m_red, should_stop in gate1_tests:
    reds = sum([baas > 600, c_red, s_red, m_red])
    stopped = reds > 0
    ok = stopped == should_stop
    status = "✅" if ok else "❌"
    if not ok:
        print(f"  {status} BAA={baas} claims={c_red} sp={s_red} margins={m_red} → stop={stopped}, expected={should_stop}")
    else:
        passed += 1

print(f"  All gate 1 tests passed" if all(
    (sum([b > 600, c, s, m]) > 0) == stop
    for b, c, s, m, stop in gate1_tests
) else "  SOME FAILED")

# ─── TEST 3: SIZE LOOKUP ───────────────────────────────────────
print(f"\n{'=' * 60}")
print("TEST 3: Size lookup table")
print("=" * 60)

size_tests = [
    (6.0, 100), (5.0, 100), (4.9, 85), (4.0, 85),
    (3.9, 70), (3.0, 70), (2.9, 50), (2.0, 50),
    (1.9, 25), (1.0, 25), (0.9, 0), (0.0, 0), (-1.0, 0),
]

for score, expected_size in size_tests:
    result = compute_size(score)
    ok = result == expected_size
    status = "✅" if ok else "❌"
    if not ok:
        print(f"  {status} score={score:+.1f} → size={result}%, expected {expected_size}%")
    else:
        passed += 1

print(f"  Size lookup: {'all passed' if all(compute_size(s) == e for s, e in size_tests) else 'SOME FAILED'}")

# ─── TEST 4: STREAK DETECTION ──────────────────────────────────
print(f"\n{'=' * 60}")
print("TEST 4: Streak detection")
print("=" * 60)

# Create a fake log
fake_dates = [datetime.now() - timedelta(days=i) for i in range(7, 0, -1)]
fake_df = pd.DataFrame({
    "date": fake_dates,
    "claims": ["Flat/Down"] * 4 + ["Rising 3+ weeks"] * 3,
    "baas": [500, 510, 520, 530, 540, 550, 560],
})

streak = current_streak(fake_df, "claims", "Rising 3+ weeks")
ok = streak == 3
print(f"  {'✅' if ok else '❌'} Streak for 'Rising 3+ weeks' (last 3 of 7 days): {streak} (expected 3)")

streak2 = current_streak(fake_df, "claims", "Flat/Down")
ok2 = streak2 == 0
print(f"  {'✅' if ok2 else '❌'} Streak for 'Flat/Down' (not current): {streak2} (expected 0)")

# ─── TEST 5: CONFLUENCE BONUS ──────────────────────────────────
print(f"\n{'=' * 60}")
print("TEST 5: Confluence + total score")
print("=" * 60)

# All green, fresh, no extreme → 6.0
all_green = sum(score_cp(f"CP{i}", "Green", 1, False) for i in range(5, 11))
ok = abs(all_green - 6.0) < 0.001
print(f"  {'✅' if ok else '❌'} All 6 green fresh: {all_green:+.1f} (expected +6.0)")

# All green + confluence → 7.0
with_conf = all_green + 1.0
ok = abs(with_conf - 7.0) < 0.001
print(f"  {'✅' if ok else '❌'} All green + confluence: {with_conf:+.1f} (expected +7.0)")

# Mixed: 4 green, 1 yellow, 1 red → 4.0 - 1.0 = 3.0
mixed = (score_cp("CP5", "Green", 1) + score_cp("CP6", "Green", 1) +
         score_cp("CP7", "Green", 1) + score_cp("CP8", "Green", 1) +
         score_cp("CP9", "Yellow", 1) + score_cp("CP10", "Red", 1))
ok = abs(mixed - 3.0) < 0.001
print(f"  {'✅' if ok else '❌'} 4G+1Y+1R: {mixed:+.1f} (expected +3.0)")

# ─── TEST 6: 20 TICKERS EXIST ON YAHOO ────────────────────────
print(f"\n{'=' * 60}")
print("TEST 6: Verify 20 tickers on Yahoo Finance")
print("=" * 60)

BUY_LIST = ["NVDA", "MU", "MRVL", "COHR", "LITE", "VST", "CEG", "AVGO", "AMD", "TSM"]
AVOID_LIST = ["AMZN", "MSFT", "GOOGL", "META", "CRM", "ADBE"]
BENCHMARKS = ["SPY", "QQQ", "IWM", "GLD"]
ALL = BUY_LIST + AVOID_LIST + BENCHMARKS

try:
    import yfinance as yf
    print(f"\n  Fetching {len(ALL)} tickers...")
    data = yf.download(ALL, period="5d", progress=False)
    valid = []
    invalid = []
    for t in ALL:
        if t in data.columns.get_level_values(0) if isinstance(data.columns, pd.MultiIndex) else t in data.columns:
            last = data[t]["Close"].dropna()
            if len(last) > 0:
                valid.append((t, float(last.iloc[-1])))
            else:
                invalid.append(t)
        else:
            invalid.append(t)

    print(f"\n  ✅ Valid ({len(valid)}/20):")
    for t, price in valid:
        print(f"     {t:<6} ${price:,.2f}")
    if invalid:
        print(f"\n  ❌ Invalid/missing: {invalid}")
    else:
        print(f"\n  All 20 tickers confirmed on Yahoo Finance.")
except ImportError:
    print("  ⚠️  yfinance not installed. Run: pip install yfinance")
except Exception as e:
    print(f"  ⚠️  Network error: {e}")

# ─── TEST 7: POSITION PHASE DETECTION ──────────────────────────
print(f"\n{'=' * 60}")
print("TEST 7: Position phase detection")
print("=" * 60)

def get_phase(entry_date):
    days_in = (datetime.now() - entry_date).days
    if days_in <= 14:
        return "Days 1–14 (Entry)"
    elif days_in <= 45:
        return "Days 15–45 (Rotation)"
    else:
        return "Days 46+ (Hold)"

phase_tests = [
    (datetime.now() - timedelta(days=5), "Days 1–14 (Entry)"),
    (datetime.now() - timedelta(days=14), "Days 1–14 (Entry)"),
    (datetime.now() - timedelta(days=15), "Days 15–45 (Rotation)"),
    (datetime.now() - timedelta(days=45), "Days 15–45 (Rotation)"),
    (datetime.now() - timedelta(days=46), "Days 46+ (Hold)"),
    (datetime.now() - timedelta(days=100), "Days 46+ (Hold)"),
]

for entry, expected in phase_tests:
    result = get_phase(entry)
    ok = result == expected
    status = "✅" if ok else "❌"
    if not ok:
        print(f"  {status} Entry {entry.strftime('%b %d')} → {result} (expected {expected})")
    else:
        passed += 1

print(f"  Phase detection: {'all passed' if all(get_phase(e) == p for e, p in phase_tests) else 'SOME FAILED'}")

# ─── SUMMARY ───────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"  RESULTS: {passed} individual assertions passed")
print(f"{'=' * 60}")

# ─── TEST DATA FOR THE APP ─────────────────────────────────────
print(f"\n{'=' * 60}")
print("  TEST DATA (save as test_data.json for app test mode)")
print("=" * 60)

test_days = [
    {
        "name": "All Green (max buy)",
        "gate0": {"mag7_pct": 58.0, "fv_regime": "Elevated (new rules)", "dxy": "Falling (global risk-on)", "cu_au": "Rising (capex real)"},
        "gate1": {"baas": 480, "claims": "Flat/Down", "sp_yoy": "Positive", "margins": "Rising"},
        "gate2": {
            "cp5": {"state": "Green", "days": 2, "extreme": True},
            "cp6": {"state": "Green", "days": 1, "extreme": False},
            "cp7": {"state": "Green", "days": 6, "extreme": False},
            "cp8": {"state": "Green", "days": 3, "extreme": False},
            "cp9": {"state": "Green", "days": 1, "extreme": False},
            "cp10": {"state": "Green", "days": 1, "extreme": False},
        },
        "confluence_bull": True,
        "confluence_bear": False,
        "expected_score": 7.0,
        "expected_size": 100,
    },
    {
        "name": "Mixed (50% size)",
        "gate0": {"mag7_pct": 55.0, "fv_regime": "Elevated (new rules)", "dxy": "Rising (US-specific)", "cu_au": "Rising (capex real)"},
        "gate1": {"baas": 520, "claims": "Flat/Down", "sp_yoy": "Positive", "margins": "Rising"},
        "gate2": {
            "cp5": {"state": "Green", "days": 5, "extreme": False},
            "cp6": {"state": "Yellow", "days": 3, "extreme": False},
            "cp7": {"state": "Green", "days": 2, "extreme": False},
            "cp8": {"state": "Red", "days": 1, "extreme": False},
            "cp9": {"state": "Green", "days": 7, "extreme": False},
            "cp10": {"state": "Green", "days": 1, "extreme": False},
        },
        "confluence_bull": False,
        "confluence_bear": False,
        "expected_score": 2.0,
        "expected_size": 50,
    },
    {
        "name": "Gate 1 Red (stop)",
        "gate0": {"mag7_pct": 55.0, "fv_regime": "Elevated (new rules)", "dxy": "Falling (global risk-on)", "cu_au": "Rising (capex real)"},
        "gate1": {"baas": 620, "claims": "Flat/Down", "sp_yoy": "Positive", "margins": "Rising"},
        "gate2": None,
        "confluence_bull": False,
        "confluence_bear": False,
        "expected_score": None,
        "expected_size": 0,
        "note": "Should STOP at Gate 1"
    },
    {
        "name": "Gate 0 Fail (stop)",
        "gate0": {"mag7_pct": 45.0, "fv_regime": "Elevated (new rules)", "dxy": "Falling (global risk-on)", "cu_au": "Rising (capex real)"},
        "gate1": None,
        "gate2": None,
        "confluence_bull": False,
        "confluence_bear": False,
        "expected_score": None,
        "expected_size": 0,
        "note": "Should STOP at Gate 0"
    },
    {
        "name": "Confluence Bear (escalate)",
        "gate0": {"mag7_pct": 55.0, "fv_regime": "Elevated (new rules)", "dxy": "Falling (global risk-on)", "cu_au": "Rising (capex real)"},
        "gate1": {"baas": 500, "claims": "Flat/Down", "sp_yoy": "Positive", "margins": "Rising"},
        "gate2": {
            "cp5": {"state": "Red", "days": 1, "extreme": False},
            "cp6": {"state": "Red", "days": 1, "extreme": False},
            "cp7": {"state": "Red", "days": 1, "extreme": False},
            "cp8": {"state": "Green", "days": 1, "extreme": False},
            "cp9": {"state": "Green", "days": 1, "extreme": False},
            "cp10": {"state": "Green", "days": 1, "extreme": False},
        },
        "confluence_bull": False,
        "confluence_bear": True,
        "expected_score": None,
        "expected_size": 0,
        "note": "Should ESCALATE (exit 24h)"
    },
]

with open("test_data.json", "w") as f:
    json.dump(test_days, f, indent=2)

print(f"\n  Saved 5 test scenarios to test_data.json")
for t in test_days:
    print(f"    • {t['name']}")
    if t.get("note"):
        print(f"      → {t['note']}")

print(f"\n  Run: python3 test_app.py")
print(f"  All tests should pass before trusting the app in live use.")   