#!/usr/bin/env python3
"""
Per-Ticker Multi-Horizon Factor & Volume History Parser
Run: python3 parsers/ticker_factor_history.py
     python3 parsers/ticker_factor_history.py --tickers NVDA AVGO RACE HUBS DDOG ADBE INTU
Output: Parsed_Data/ticker_factor_history.json

Computes per-ticker histories across 3m, 6m, 1y, and 2y lookbacks for:
  - momentum (cumulative return, trailing momentum, RSI)
  - volume (average daily volume, RVOL vs 20d avg, volume trend)
  - bab (rolling beta vs SPY and low-beta BAB score)
  - qmj (fundamental ROE/margins/leverage + return quality score)
  - factor_v (composite per-ticker factor score across horizons + history)
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from config import Parsed_Data, Source_Data, TTL_FUNDAMENTALS
    Parsed_Data.ensure_dir()
    OUTPUT_FILE = Parsed_Data.get("ticker_factor_history.json")
    FUND_CACHE_FILE = Parsed_Data.FUNDAMENTALS_CACHE
    CONSTITUENTS_FILE = Source_Data.CONSTITUENTS
    FUND_TTL_SEC = int(TTL_FUNDAMENTALS)
except Exception:
    OUTPUT_FILE = Path("ticker_factor_history.json")
    FUND_CACHE_FILE = Path("fundamentals_cache.json")
    CONSTITUENTS_FILE = Path("sp500_constituents.csv")
    FUND_TTL_SEC = 86400

HORIZONS = {
    "3m": 63,
    "6m": 126,
    "1y": 252,
    "2y": 504,
}
BATCH_SIZE = 50
DELAY_BETWEEN_BATCHES = 1.5
BENCHMARK = "SPY"


def load_universe(cli_tickers: list[str] | None = None) -> list[str]:
    """Resolve target ticker list from CLI args, local constituents CSV, or GitHub fallback."""
    if cli_tickers:
        cleaned = [t.strip().upper().replace(".", "-") for t in cli_tickers if t.strip()]
        return list(dict.fromkeys(cleaned))

    if CONSTITUENTS_FILE.exists():
        df = pd.read_csv(CONSTITUENTS_FILE)
        col = "Symbol" if "Symbol" in df.columns else "Ticker" if "Ticker" in df.columns else None
        if col:
            tickers = df[col].astype(str).str.replace(".", "-", regex=False).str.strip().tolist()
            return list(dict.fromkeys([t for t in tickers if t]))

    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
    df = pd.read_csv(url)
    tickers = df["Symbol"].astype(str).str.replace(".", "-", regex=False).str.strip().tolist()
    return list(dict.fromkeys([t for t in tickers if t]))


def download_ohlcv_2y(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download 2 years of daily adjusted Close and Volume for tickers + SPY benchmark."""
    all_targets = list(dict.fromkeys([BENCHMARK] + tickers))
    closes_dict: dict[str, pd.Series] = {}
    volumes_dict: dict[str, pd.Series] = {}

    total_batches = (len(all_targets) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(all_targets), BATCH_SIZE):
        batch = all_targets[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"  Batch {batch_num}/{total_batches}: {len(batch)} tickers...", end=" ")

        try:
            data = yf.download(
                batch,
                period="2y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if data is not None and not data.empty:
                if isinstance(data.columns, pd.MultiIndex):
                    close_df = data["Close"] if "Close" in data.columns.get_level_values(0) else pd.DataFrame()
                    vol_df = data["Volume"] if "Volume" in data.columns.get_level_values(0) else pd.DataFrame()
                else:
                    t0 = batch[0]
                    close_df = pd.DataFrame({t0: data["Close"]}) if "Close" in data else pd.DataFrame()
                    vol_df = pd.DataFrame({t0: data["Volume"]}) if "Volume" in data else pd.DataFrame()

                got = 0
                for t in batch:
                    if not close_df.empty and t in close_df.columns:
                        c_s = close_df[t].dropna()
                        if len(c_s) >= 30:
                            closes_dict[t] = c_s
                            got += 1
                    if not vol_df.empty and t in vol_df.columns:
                        v_s = vol_df[t].dropna()
                        if len(v_s) >= 30:
                            volumes_dict[t] = v_s

                print(f"got {got}")
            else:
                print("empty response")
        except Exception as e:
            print(f"error: {e}")

        if i + BATCH_SIZE < len(all_targets):
            time.sleep(DELAY_BETWEEN_BATCHES)

    closes_df = pd.DataFrame(closes_dict).sort_index()
    volumes_df = pd.DataFrame(volumes_dict).sort_index()
    return closes_df, volumes_df


def load_fundamentals_cached(tickers: list[str], refresh_days: int = 1) -> dict[str, dict]:
    """Fetch fundamental quality fields (ROE, margins, debt/equity) with disk cache."""
    cache: dict = {"updated_at": None, "tickers": {}}
    if FUND_CACHE_FILE.exists():
        try:
            loaded = json.loads(FUND_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache = loaded
        except Exception:
            pass

    now = datetime.now()
    ticker_cache = cache.get("tickers", {})
    results: dict[str, dict] = {}
    to_fetch: list[str] = []

    for t in tickers:
        entry = ticker_cache.get(t)
        if isinstance(entry, dict) and entry.get("fetched_at"):
            try:
                age_sec = (now - datetime.fromisoformat(entry["fetched_at"])).total_seconds()
                if age_sec < FUND_TTL_SEC * max(1, refresh_days):
                    results[t] = entry.get("metrics", {})
                    continue
            except Exception:
                pass
        to_fetch.append(t)

    for idx, t in enumerate(to_fetch, start=1):
        yf_sym = t.replace("-", ".")
        metrics = {
            "roe": None,
            "operating_margin": None,
            "profit_margin": None,
            "debt_to_equity": None,
        }
        try:
            info = yf.Ticker(yf_sym).info or {}
            metrics["roe"] = info.get("returnOnEquity")
            metrics["operating_margin"] = info.get("operatingMargins")
            metrics["profit_margin"] = info.get("profitMargins")
            metrics["debt_to_equity"] = info.get("debtToEquity")
        except Exception:
            pass

        results[t] = metrics
        ticker_cache[t] = {
            "fetched_at": now.isoformat(),
            "metrics": metrics,
        }
        if idx % 25 == 0:
            time.sleep(0.5)

    cache["updated_at"] = now.isoformat()
    cache["tickers"] = ticker_cache
    try:
        FUND_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = FUND_CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        tmp.replace(FUND_CACHE_FILE)
    except Exception:
        pass

    return results


def _rsi_latest(closes: pd.Series, window: int = 14) -> float | None:
    if closes is None or len(closes) < window + 1:
        return None
    delta = closes.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    val = rsi.dropna().iloc[-1] if not rsi.dropna().empty else np.nan
    return round(float(val), 2) if pd.notna(val) else None


def _compute_fundamental_qmj_score(metrics: dict, sub_ret: pd.Series) -> float:
    """Compute a bounded [-1.0, +1.0] QMJ quality score from fundamentals + return consistency."""
    scores: list[float] = []

    roe = metrics.get("roe")
    if isinstance(roe, (int, float)) and not np.isnan(roe):
        # >15% ROE positive, <0% negative
        scores.append(float(np.clip((roe - 0.10) / 0.25, -1.0, 1.0)))

    op_m = metrics.get("operating_margin")
    if isinstance(op_m, (int, float)) and not np.isnan(op_m):
        scores.append(float(np.clip((op_m - 0.12) / 0.20, -1.0, 1.0)))

    d2e = metrics.get("debt_to_equity")
    if isinstance(d2e, (int, float)) and not np.isnan(d2e) and d2e >= 0:
        # Lower leverage = higher quality (D/E < 50 -> +1, D/E > 250 -> -1)
        scores.append(float(np.clip((120.0 - d2e) / 130.0, -1.0, 1.0)))

    if sub_ret is not None and len(sub_ret.dropna()) >= 10:
        r_clean = sub_ret.dropna()
        vol = float(r_clean.std())
        if vol > 0:
            sharpe_like = float(r_clean.mean() / vol) * np.sqrt(252)
            scores.append(float(np.clip(sharpe_like / 2.0, -1.0, 1.0)))

    if not scores:
        return 0.0
    return round(float(np.mean(scores)), 4)


def compute_ticker_histories(
    tickers: list[str],
    closes_df: pd.DataFrame,
    volumes_df: pd.DataFrame,
    fundamentals_map: dict[str, dict],
) -> dict:
    """Build 3m, 6m, 1y, and 2y factor/volume histories per ticker."""
    spy_closes = closes_df[BENCHMARK].dropna() if BENCHMARK in closes_df.columns else pd.Series(dtype=float)
    spy_ret = spy_closes.pct_change()

    per_ticker: dict[str, dict] = {}

    for t in tickers:
        if t not in closes_df.columns:
            continue

        c_series = closes_df[t].dropna()
        if len(c_series) < 20:
            continue

        v_series = volumes_df[t].reindex(c_series.index).dropna() if t in volumes_df.columns else pd.Series(dtype=float)
        r_series = c_series.pct_change()
        metrics = fundamentals_map.get(t, {})

        horizons_out: dict[str, dict] = {}
        daily_history: list[dict] = []

        # Rolling series across full available window (up to 2y) for time-series output
        vol_20_avg = v_series.rolling(20).mean() if not v_series.empty else pd.Series(dtype=float)
        rvol_series = (v_series / vol_20_avg.replace(0.0, np.nan)) if not v_series.empty else pd.Series(dtype=float)

        if not spy_ret.empty:
            aligned_t, aligned_m = r_series.align(spy_ret, join="inner")
            cov_63 = aligned_t.rolling(63, min_periods=20).cov(aligned_m)
            var_63 = aligned_m.rolling(63, min_periods=20).var().replace(0.0, np.nan)
            rolling_beta = (cov_63 / var_63).clip(-2.0, 4.0)
        else:
            rolling_beta = pd.Series(dtype=float)

        for label, days in HORIZONS.items():
            sub_c = c_series.tail(days)
            if len(sub_c) < 5:
                continue

            sub_r = sub_c.pct_change().dropna()
            cum_ret_pct = round(float((sub_c.iloc[-1] / sub_c.iloc[0] - 1.0) * 100.0), 2)
            mom_score = round(float(np.clip(cum_ret_pct / 50.0, -1.5, 1.5)), 4)
            rsi_val = _rsi_latest(sub_c, window=14)

            # Volume metrics for horizon
            sub_v = v_series.reindex(sub_c.index).dropna()
            if not sub_v.empty:
                avg_vol = float(sub_v.mean())
                latest_rvol = float(rvol_series.reindex(sub_c.index).dropna().iloc[-1]) if not rvol_series.reindex(sub_c.index).dropna().empty else 1.0
                half = max(1, len(sub_v) // 2)
                first_half_v = float(sub_v.iloc[:half].mean())
                second_half_v = float(sub_v.iloc[half:].mean())
                vol_change_pct = round(((second_half_v / first_half_v) - 1.0) * 100.0, 2) if first_half_v > 0 else 0.0
                vol_score = round(float(np.clip((latest_rvol - 1.0) * 0.6 + (vol_change_pct / 100.0) * 0.4, -1.0, 1.0)), 4)
            else:
                avg_vol = None
                latest_rvol = None
                vol_change_pct = None
                vol_score = 0.0

            # BAB (Betting Against Beta) over horizon
            beta_val = None
            bab_score = 0.0
            if not spy_ret.empty and len(sub_r) >= 15:
                st_r, sm_r = r_series.reindex(sub_c.index).dropna().align(spy_ret.reindex(sub_c.index).dropna(), join="inner")
                m_var = float(sm_r.var())
                if len(st_r) >= 15 and m_var > 0:
                    beta_raw = float(np.cov(st_r, sm_r)[0, 1] / m_var)
                    beta_val = round(float(np.clip(beta_raw, -1.0, 4.0)), 3)
                    # BAB favors lower beta relative to market beta=1.0
                    bab_score = round(float(np.clip(1.0 - beta_val, -1.5, 1.5)), 4)

            # QMJ (Quality Minus Junk) over horizon
            qmj_score = _compute_fundamental_qmj_score(metrics, sub_r)

            # Factor V composite over horizon (equal-weighted across Momentum, Volume, BAB, QMJ)
            factor_v_score = round(float(np.mean([mom_score, vol_score, bab_score, qmj_score])), 4)

            horizons_out[label] = {
                "lookback_days": days,
                "start_date": str(sub_c.index[0].date()),
                "end_date": str(sub_c.index[-1].date()),
                "momentum": {
                    "return_pct": cum_ret_pct,
                    "rsi_14": rsi_val,
                    "score": mom_score,
                },
                "volume": {
                    "avg_daily_volume": round(avg_vol, 0) if avg_vol is not None else None,
                    "rvol_20d": round(latest_rvol, 2) if latest_rvol is not None else None,
                    "half_period_change_pct": vol_change_pct,
                    "score": vol_score,
                },
                "bab": {
                    "beta_vs_spy": beta_val,
                    "score": bab_score,
                },
                "qmj": {
                    "roe": metrics.get("roe"),
                    "operating_margin": metrics.get("operating_margin"),
                    "debt_to_equity": metrics.get("debt_to_equity"),
                    "score": qmj_score,
                },
                "factor_v": {
                    "score": factor_v_score,
                },
            }

        # Compact daily history series (up to 2y) for charts/inspection
        for dt_idx, px in c_series.items():
            px_f = float(px)
            vol_f = float(v_series.get(dt_idx, np.nan)) if not v_series.empty else np.nan
            rvol_f = float(rvol_series.get(dt_idx, np.nan)) if not rvol_series.empty else np.nan
            beta_f = float(rolling_beta.get(dt_idx, np.nan)) if not rolling_beta.empty else np.nan
            bab_pt = float(np.clip(1.0 - beta_f, -1.5, 1.5)) if pd.notna(beta_f) else 0.0
            mom_20d = float((px_f / float(c_series.shift(20).get(dt_idx, px_f)) - 1.0)) if pd.notna(c_series.shift(20).get(dt_idx, np.nan)) and float(c_series.shift(20).get(dt_idx, 0.0)) > 0 else 0.0
            mom_pt = float(np.clip(mom_20d / 0.25, -1.5, 1.5))
            vol_pt = float(np.clip((rvol_f - 1.0), -1.0, 1.0)) if pd.notna(rvol_f) else 0.0
            qmj_pt = _compute_fundamental_qmj_score(metrics, r_series.loc[:dt_idx].tail(63))
            fv_pt = round(float(np.mean([mom_pt, vol_pt, bab_pt, qmj_pt])), 4)

            daily_history.append({
                "date": str(dt_idx.date()),
                "close": round(px_f, 2),
                "volume": int(vol_f) if pd.notna(vol_f) else None,
                "rvol_20d": round(rvol_f, 2) if pd.notna(rvol_f) else None,
                "beta_63d": round(beta_f, 3) if pd.notna(beta_f) else None,
                "momentum_score": round(mom_pt, 4),
                "volume_score": round(vol_pt, 4),
                "bab_score": round(bab_pt, 4),
                "qmj_score": round(qmj_pt, 4),
                "factor_v": fv_pt,
            })

        per_ticker[t] = {
            "latest_date": str(c_series.index[-1].date()),
            "latest_close": round(float(c_series.iloc[-1]), 2),
            "horizons": horizons_out,
            "history": daily_history,
        }

    return {
        "benchmark": BENCHMARK,
        "horizons": list(HORIZONS.keys()),
        "tickers_count": len(per_ticker),
        "generated_at": datetime.now().isoformat(),
        "fetched_at": datetime.now().isoformat(),
        "tickers": per_ticker,
    }


def save_output(payload: dict, output_path: Path = OUTPUT_FILE) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(output_path)
    print(f"\n✅ Saved per-ticker factor history ({payload['tickers_count']} tickers) → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 3m/6m/1y/2y per-ticker factor & volume history.")
    parser.add_argument("--tickers", nargs="+", help="Optional subset of tickers (e.g., NVDA AVGO RACE HUBS)")
    parser.add_argument("--skip-fundamentals", action="store_true", help="Skip yFinance .info fundamental lookup")
    args = parser.parse_args()

    print("=" * 60)
    print("  Per-Ticker Factor & Volume History (3m, 6m, 1y, 2y)")
    print("=" * 60)

    tickers = load_universe(args.tickers)
    print(f"\n[1/3] Target tickers: {len(tickers)}")

    print("\n[2/3] Downloading 2-year OHLCV data via yfinance...")
    closes_df, volumes_df = download_ohlcv_2y(tickers)

    if args.skip_fundamentals:
        fundamentals_map = {t: {} for t in tickers}
    else:
        print("\n[3/3] Loading/fetching fundamental QMJ metrics (cached)...")
        fundamentals_map = load_fundamentals_cached(tickers)

    payload = compute_ticker_histories(tickers, closes_df, volumes_df, fundamentals_map)
    save_output(payload)


if __name__ == "__main__":
    main()