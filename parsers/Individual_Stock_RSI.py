#!/usr/bin/env python3
"""
Calc_Sp500_RSI.py — RSI(14) for all 503 S&P 500 stocks vs SPY
Run:    python3 Calc_Sp500_RSI.py
Output: sp500_rsi.json (read by app.py)

Takes ~60 seconds (+ retry pass for failures).
"""

import io
import json
import time
import pandas as pd
import requests
import yfinance as yf
from datetime import datetime

OUTPUT_FILE = "sp500_rsi.json"
BATCH_SIZE = 50
DELAY = 1.5
PERIOD = "3mo"


def get_tickers():
    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return df["Symbol"].str.replace(".", "-", regex=False).tolist()


def compute_rsi(closes, period=14):
    if len(closes) < period + 1:
        return None
    delta = closes.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    if pd.isna(val):
        return None
    return float(val)


def main():
    print("Fetching S&P 500 tickers...")
    tickers = get_tickers()
    tickers = list(dict.fromkeys(tickers))  # remove duplicates, preserve order
    print(f"  {len(tickers)} tickers")

    # Get SPY RSI as reference
    print("Fetching SPY...")
    spy_data = yf.download("SPY", period=PERIOD, auto_adjust=True, progress=False)
    if isinstance(spy_data.columns, pd.MultiIndex):
        spy_closes = spy_data["Close"]["SPY"].dropna()
    else:
        spy_closes = spy_data["Close"].dropna()
    spy_rsi = compute_rsi(spy_closes, 14)   

    if spy_rsi is None:
        print("  ❌ Could not compute SPY RSI. Aborting.")
        return
    print(f"  SPY RSI: {spy_rsi:.1f}")
        # Download all tickers in batches
    all_rsi = {}
    failed = list(tickers)  # start with all as "failed"
    total_batches = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"  Batch {batch_num}/{total_batches}...", end=" ")

        try:
            data = yf.download(batch, period=PERIOD, interval="1d",
                              auto_adjust=True, progress=False, threads=True)
            if data is not None and not data.empty:
                if isinstance(data.columns, pd.MultiIndex):
                    closes_df = data["Close"]
                else:
                    closes_df = data

                ok = 0
                for t in batch:
                    try:
                        if t in closes_df.columns:
                            closes = closes_df[t].dropna()
                            rsi = compute_rsi(closes, 14)
                            if rsi is not None:
                                all_rsi[t] = rsi
                                ok += 1
                                failed.remove(t)
                    except Exception:
                        pass
                print(f"{ok} ok")
            else:
                print("empty")
        except Exception as e:
            print(f"error: {e}")

        if i + BATCH_SIZE < len(tickers):
            time.sleep(DELAY)

    # ── RETRY PASS: try failed tickers one by one ──
    if failed:
        print(f"\n  Retrying {len(failed)} failed tickers individually...")
        for t in failed[:]:
            try:
                data = yf.download(t, period=PERIOD, interval="1d",
                                  auto_adjust=True, progress=False)
                if data is not None and not data.empty:
                    closes = data["Close"].dropna()
                    rsi = compute_rsi(closes, 14)
                    if rsi is not None:
                        all_rsi[t] = rsi
                        failed.remove(t)
                        print(f"    ✓ {t}: RSI={rsi:.1f}")
            except Exception:
                pass
            time.sleep(0.5)

        if failed:
            print(f"\n  ⚠ {len(failed)} tickers still missing: {failed}")   

    # ── RETRY PASS: try failed tickers one by one ──
    if failed:
        print(f"\n  Retrying {len(failed)} failed tickers individually...")
        for t in failed[:]:
            try:
                data = yf.download(t, period=PERIOD, interval="1d",
                                  auto_adjust=True, progress=False)
                if data is not None and not data.empty:
                    if isinstance(data.columns, pd.MultiIndex):
                        closes = data["Close"][t].dropna()
                    else:
                        closes = data["Close"].dropna()
                    rsi = compute_rsi(closes, 14)
                    if rsi is not None:
                        all_rsi[t] = rsi
                        failed.remove(t)
                        print(f"    ✓ {t}: RSI={rsi:.1f}")
            except Exception:
                pass
            time.sleep(0.5)

        if failed:
            print(f"\n  ⚠ {len(failed)} tickers still missing: {failed}")

        # ── COVERAGE CHECK ──
    coverage = len(all_rsi) / len(tickers) * 100
    if coverage < 90:
        print(f"\n  ⚠️  LOW COVERAGE: only {len(all_rsi)}/{len(tickers)} ({coverage:.0f}%)")
        print(f"      Missing: {failed}")   

    # Build rows with relative signal (sorted by RSI, lowest first)
    rows = []
    for t, rsi in sorted(all_rsi.items(), key=lambda x: x[1]):
        delta = rsi - spy_rsi
        if delta > 15:
            signal = "Outperforming"
        elif delta > 5:
            signal = "Above"
        elif delta >= -5:
            signal = "In line"
        elif delta >= -15:
            signal = "Below"
        else:
            signal = "Oversold rel."
        rows.append({
            "Ticker": t,
            "RSI 14d": round(rsi, 1),
            "vs SPY": round(delta, 1),
            "Signal": signal,
        })

    # Summary
    oversold = [r for r in rows if r["Signal"] == "Oversold rel."]
    below = [r for r in rows if r["Signal"] == "Below"]
    in_line = [r for r in rows if r["Signal"] == "In line"]
    above = [r for r in rows if r["Signal"] == "Above"]
    outperf = [r for r in rows if r["Signal"] == "Outperforming"]

    # ── KEY: actionable signal based on breadth of weakness ──
    n_oversold = len(oversold)
    n_below = len(below)
    total = len(rows)

    if n_oversold >= 50:
        key = "EXTREME SELL-OFF — >50 stocks oversold vs SPY. Full-size buy zone."
    elif n_oversold >= 30:
        key = "BROAD WEAKNESS — 30+ stocks oversold. Scale in (Visser setup)."
    elif n_oversold >= 15:
        key = "SELECTIVE WEAKNESS — 15-29 oversold. Look at individual names."
    elif n_oversold < 15 and n_below < 50:
        key = "BALANCED — No broad signal. Hold."
    elif n_oversold < 10 and len(outperf) >= 80:
        key = "CROWDED — 80+ outperforming, few oversold. Don't chase."
    else:
        key = "NEUTRAL — No clear signal."   

    # Save JSON
    output = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "spy_rsi": round(spy_rsi, 1),
        "tickers_expected": len(tickers),
        "tickers_used": len(all_rsi),
        "coverage_pct": round(coverage, 1),
        "missing": failed,
        "summary": {
            "oversold_rel": len(oversold),
            "below": len(below),
            "in_line": len(in_line),
            "above": len(above),
            "outperforming": len(outperf),
        },
        "rows": rows,
        "computed_at": datetime.now().isoformat(),
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2)

    # Full lists by category
    print(f"  {'─' * 48}")
    print(f"  🔴 OVERSOLD REL. (vs SPY < -15) — {len(oversold)} stocks")
    print(f"  {'─' * 48}")
    for r in oversold:
        print(f"    {r['Ticker']:<6} RSI={r['RSI 14d']:>5}  vs SPY={r['vs SPY']:+.0f}")

    print(f"\n  {'─' * 48}")
    print(f"  🟠 BELOW (vs SPY -15 to -5) — {len(below)} stocks")
    print(f"  {'─' * 48}")
    for r in below:
        print(f"    {r['Ticker']:<6} RSI={r['RSI 14d']:>5}  vs SPY={r['vs SPY']:+.0f}")

    print(f"\n  {'─' * 48}")
    print(f"  ⚪ IN LINE (vs SPY -5 to +5) — {len(in_line)} stocks")
    print(f"  {'─' * 48}")
    for r in in_line:
        print(f"    {r['Ticker']:<6} RSI={r['RSI 14d']:>5}  vs SPY={r['vs SPY']:+.0f}")

    print(f"\n  {'─' * 48}")
    print(f"  🟡 ABOVE (vs SPY +5 to +15) — {len(above)} stocks")
    print(f"  {'─' * 48}")
    for r in above:
        print(f"    {r['Ticker']:<6} RSI={r['RSI 14d']:>5}  vs SPY={r['vs SPY']:+.0f}")

    print(f"\n  {'─' * 48}")
    print(f"  🟢 OUTPERFORMING (vs SPY > +15) — {len(outperf)} stocks")
    print(f"  {'─' * 48}")
    for r in outperf:
        print(f"    {r['Ticker']:<6} RSI={r['RSI 14d']:>5}  vs SPY={r['vs SPY']:+.0f}")

    print(f"\n{'=' * 50}")
    print(f"  Saved to: {OUTPUT_FILE}")
    print(f"{'=' * 50}")   


if __name__ == "__main__":
    main()   