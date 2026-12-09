#!/usr/bin/env python3
"""
cp2_jobless_claims.py — Gate 1 / CP2: Weekly Initial Jobless Claims (FRED ICSA).

Setup & Run:
  1. Ensure packages are installed:
       pip install pandas numpy requests certifi
  2. Run standalone to fetch ICSA (past 365 days / ~52 weeks), write
     Parsed_Data/jobless_claims_data.json, and print the CP2 evaluation + snapshot:
       python Code_Modules/Data/cp2_jobless_claims.py
  3. Evaluate existing JSON without hitting FRED:
       python Code_Modules/Data/cp2_jobless_claims.py --offline

Rules Implemented (Gate 1 — CP2):
  - Source: FRED ICSA (Initial Claims, Number, Seasonally Adjusted, Weekly).
  - RED (Veto) if EITHER:
      1. Rising for 3+ consecutive weekly prints (N-day/week persistence filter)
      2. 52-week Z-score > +2.0 std devs above 52-week rolling mean
  - GREEN otherwise.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import ssl
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

try:
    import certifi
except ImportError:
    certifi = None

SERIES_ID = "ICSA"
SERIES_PAGE_URL = "https://fred.stlouisfed.org/series/ICSA"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
LOOKBACK_DAYS = 365
RISING_STREAK_RED = 3
ZSCORE_WINDOW_WEEKS = 52
ZSCORE_RED_THRESHOLD = 2.0


def _resolve_default_output() -> Path:
    """Resolve Parsed_Data/jobless_claims_data.json regardless of working directory."""
    here = Path(__file__).resolve().parent
    for candidate_root in (here, here.parent, here.parent.parent):
        parsed_dir = candidate_root / "Parsed_Data"
        if parsed_dir.is_dir():
            return parsed_dir / "jobless_claims_data.json"
    return here / "jobless_claims_data.json"


OUTPUT_FILE = _resolve_default_output()


def _ca_bundle() -> str | bool:
    return certifi.where() if certifi is not None else True


def _build_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def fetch_csv(
    lookback_days: int = LOOKBACK_DAYS,
    timeout: tuple[int, int] = (10, 60),
    retries: int = 3,
) -> str:
    """Download ICSA CSV from FRED with retries, fallback URL, and SSL handling."""
    start_str = (
        datetime.now(timezone.utc) - timedelta(days=int(lookback_days) + 30)
    ).strftime("%Y-%m-%d")

    candidate_urls = [
        f"{FRED_CSV_URL}?id={SERIES_ID}",
        f"{FRED_CSV_URL}?id={SERIES_ID}&cosd={start_str}",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/csv,text/plain,*/*;q=0.8",
    }

    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        for url in candidate_urls:
            try:
                resp = requests.get(
                    url,
                    headers=headers,
                    timeout=timeout,
                    verify=_ca_bundle(),
                )
                resp.raise_for_status()
                text = resp.text or ""
                if len(text.strip()) > 20 and "<html" not in text.lower()[:200]:
                    return text
            except requests.exceptions.SSLError:
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(
                        req, context=_build_ssl_context(), timeout=timeout[1]
                    ) as r:
                        text = r.read().decode("utf-8")
                        if len(text.strip()) > 20 and "<html" not in text.lower()[:200]:
                            return text
                except Exception as ssl_exc:
                    last_exc = ssl_exc
            except Exception as exc:
                last_exc = exc

        if attempt < retries:
            sleep_sec = 2 * attempt
            print(
                f"Attempt {attempt}/{retries} timed out/failed; retrying in {sleep_sec}s..."
            )
            time.sleep(sleep_sec)

    raise RuntimeError(
        f"Failed to fetch {SERIES_ID} CSV from FRED after {retries} attempts."
    ) from last_exc


def parse(csv_text: str, lookback_days: int = LOOKBACK_DAYS) -> dict:
    """Parse FRED ICSA CSV text into a structured weekly time-series payload."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return {}

    date_col = (
        "observation_date" if "observation_date" in reader.fieldnames else reader.fieldnames[0]
    )
    val_col = SERIES_ID if SERIES_ID in reader.fieldnames else reader.fieldnames[-1]

    rows = [
        row
        for row in reader
        if row.get(date_col)
        and row.get(val_col)
        and row[val_col].strip() not in (".", "", "NaN", "None")
    ]
    if not rows:
        return {}

    rows.sort(key=lambda r: r[date_col])

    cutoff_str = (
        datetime.now(timezone.utc) - timedelta(days=int(lookback_days))
    ).strftime("%Y-%m-%d")
    recent_rows = [r for r in rows if r[date_col] >= cutoff_str] or rows

    series_points = []
    for r in recent_rows:
        claims_val = float(r[val_col])
        series_points.append(
            {
                "date": r[date_col].strip(),
                "value": round(claims_val, 0),
                "claims_k": round(claims_val / 1000.0, 2),
            }
        )

    start_pt = series_points[0]
    latest_pt = series_points[-1]

    return {
        "series_id": SERIES_ID,
        "series_name": "Initial Claims (Seasonally Adjusted, Weekly)",
        "source_url": SERIES_PAGE_URL,
        "units": "Number, Seasonally Adjusted",
        "frequency": "Weekly",
        "lookback_days": int(lookback_days),
        "start_date": start_pt["date"],
        "end_date": latest_pt["date"],
        "num_points": len(series_points),
        "latest": latest_pt,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeseries": series_points,
        "observations": [{"date": p["date"], "value": p["value"]} for p in series_points],
    }


def _extract_series_df(payload: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        df = payload.copy()
    elif isinstance(payload, dict):
        records = payload.get("timeseries") or payload.get("observations") or []
        if not isinstance(records, list) or not records:
            return pd.DataFrame(columns=["date", "claims"])
        df = pd.DataFrame(records)
    else:
        return pd.DataFrame(columns=["date", "claims"])

    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "claims"])

    v_col = next((c for c in ("value", "claims", "close") if c in df.columns), None)
    if not v_col:
        return pd.DataFrame(columns=["date", "claims"])

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["claims"] = pd.to_numeric(df[v_col], errors="coerce")
    df = df.dropna(subset=["date", "claims"]).drop_duplicates(subset=["date"], keep="last")
    return df.sort_values("date").reset_index(drop=True)[["date", "claims"]]


def build_jobless_snapshot(payload_or_df: dict[str, Any] | pd.DataFrame) -> dict[str, Any]:
    """Build a compact snapshot of current initial jobless claims levels, averages, and recent prints."""
    df = _extract_series_df(payload_or_df)
    if df.empty:
        return {
            "as_of": None,
            "latest_claims": None,
            "latest_claims_k": None,
            "prior_claims": None,
            "prior_claims_k": None,
            "wow_change": None,
            "wow_change_k": None,
            "four_week_avg": None,
            "four_week_avg_k": None,
            "yoy_change_k": None,
            "window_min_k": None,
            "window_max_k": None,
            "recent_4_weeks": [],
        }

    latest_row = df.iloc[-1]
    latest_claims = float(latest_row["claims"])
    prior_claims = float(df.iloc[-2]["claims"]) if len(df) >= 2 else None
    wow_change = (latest_claims - prior_claims) if prior_claims is not None else None

    tail_4 = df.tail(4)["claims"]
    four_wk_avg = float(tail_4.mean()) if not tail_4.empty else None

    yoy_change_k: float | None = None
    if len(df) >= 52:
        yr_ago_claims = float(df.iloc[-52]["claims"])
        yoy_change_k = round((latest_claims - yr_ago_claims) / 1000.0, 2)

    recent_4_weeks = [
        {
            "date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
            "claims": int(round(float(r["claims"]))),
            "claims_k": round(float(r["claims"]) / 1000.0, 2),
        }
        for _, r in df.tail(4).iterrows()
    ]

    return {
        "as_of": pd.Timestamp(latest_row["date"]).strftime("%Y-%m-%d"),
        "latest_claims": int(round(latest_claims)),
        "latest_claims_k": round(latest_claims / 1000.0, 2),
        "prior_claims": int(round(prior_claims)) if prior_claims is not None else None,
        "prior_claims_k": round(prior_claims / 1000.0, 2) if prior_claims is not None else None,
        "wow_change": int(round(wow_change)) if wow_change is not None else None,
        "wow_change_k": round(wow_change / 1000.0, 2) if wow_change is not None else None,
        "four_week_avg": int(round(four_wk_avg)) if four_wk_avg is not None else None,
        "four_week_avg_k": round(four_wk_avg / 1000.0, 2) if four_wk_avg is not None else None,
        "yoy_change_k": yoy_change_k,
        "window_min_k": round(float(df["claims"].min()) / 1000.0, 2),
        "window_max_k": round(float(df["claims"].max()) / 1000.0, 2),
        "recent_4_weeks": recent_4_weeks,
    }


def evaluate_cp2_jobless_claims(
    payload_or_df: dict[str, Any] | pd.DataFrame,
    zscore_window: int = ZSCORE_WINDOW_WEEKS,
) -> dict[str, Any]:
    """Evaluate Gate 1 CP2 (Initial Jobless Claims) veto rules and return diagnostics + snapshot."""
    df = _extract_series_df(payload_or_df)
    snapshot = build_jobless_snapshot(df)

    if df.empty or len(df) < 4:
        return {
            "checkpoint": "CP2",
            "name": "Initial Jobless Claims",
            "status": "UNKNOWN",
            "passed": False,
            "as_of": None,
            "latest_claims": None,
            "latest_claims_k": None,
            "weekly_change": None,
            "weekly_change_k": None,
            "rising_streak_weeks": 0,
            "mean_52w_k": None,
            "std_52w_k": None,
            "z_score_52w": None,
            "triggers": ["Insufficient ICSA observations (< 4 weekly prints)."],
            "summary": "UNKNOWN — Missing or insufficient ICSA data.",
            "snapshot": snapshot,
            "series_df": pd.DataFrame(),
        }

    df["weekly_diff"] = df["claims"].diff()
    df["sma_52w"] = df["claims"].rolling(window=zscore_window, min_periods=8).mean()
    df["std_52w"] = df["claims"].rolling(window=zscore_window, min_periods=8).std(ddof=1)
    df["z_score_52w"] = (df["claims"] - df["sma_52w"]) / df["std_52w"].replace(0, np.nan)
    df["claims_k"] = df["claims"] / 1000.0
    df["sma_52w_k"] = df["sma_52w"] / 1000.0

    latest = df.iloc[-1]
    latest_claims = float(latest["claims"])
    latest_k = latest_claims / 1000.0
    wk_diff = float(latest["weekly_diff"]) if pd.notna(latest["weekly_diff"]) else 0.0
    wk_diff_k = wk_diff / 1000.0
    mean_52w = float(latest["sma_52w"]) if pd.notna(latest["sma_52w"]) else None
    std_52w = float(latest["std_52w"]) if pd.notna(latest["std_52w"]) else None
    z_52w = float(latest["z_score_52w"]) if pd.notna(latest["z_score_52w"]) else None

    rising_streak = 0
    for d in reversed(df["weekly_diff"].dropna().tolist()):
        if d > 0:
            rising_streak += 1
        else:
            break

    triggers: list[str] = []
    if rising_streak >= RISING_STREAK_RED:
        triggers.append(
            f"Rising {rising_streak} consecutive weeks (>= {RISING_STREAK_RED}w rule)"
        )
    if z_52w is not None and z_52w > ZSCORE_RED_THRESHOLD:
        triggers.append(f"52w Z-score {z_52w:+.2f}σ (> +{ZSCORE_RED_THRESHOLD:.1f}σ threshold)")

    is_red = len(triggers) > 0
    status = "RED" if is_red else "GREEN"
    passed = not is_red

    if is_red:
        summary = f"RED (VETO) — {'; '.join(triggers)}"
    else:
        z_str = f"{z_52w:+.2f}σ" if z_52w is not None else "N/A"
        summary = (
            f"GREEN — {latest_k:.1f}K ({wk_diff_k:+.1f}K WoW), "
            f"rising streak: {rising_streak}w, 52w Z: {z_str}"
        )

    return {
        "checkpoint": "CP2",
        "name": "Initial Jobless Claims",
        "status": status,
        "passed": passed,
        "as_of": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
        "latest_claims": int(round(latest_claims)),
        "latest_claims_k": round(latest_k, 2),
        "weekly_change": int(round(wk_diff)),
        "weekly_change_k": round(wk_diff_k, 2),
        "rising_streak_weeks": rising_streak,
        "mean_52w_k": round(mean_52w / 1000.0, 2) if mean_52w is not None else None,
        "std_52w_k": round(std_52w / 1000.0, 2) if std_52w is not None else None,
        "z_score_52w": round(z_52w, 3) if z_52w is not None else None,
        "triggers": triggers,
        "summary": summary,
        "snapshot": snapshot,
        "series_df": df,
    }


def _find_existing_cache(out_path: Path, fallback_arg: str = "") -> Path | None:
    """Locate an existing jobless_claims_data.json cache if live fetch fails."""
    candidates: list[Path] = []
    if fallback_arg:
        candidates.append(Path(fallback_arg))
    candidates.append(out_path)

    here = Path(__file__).resolve().parent
    for base in (here, here.parent, here.parent.parent):
        candidates.append(base / "Parsed_Data" / "jobless_claims_data.json")
        candidates.append(base / "Parsed_Data" / "empsit_data.json")
        candidates.append(base / "Source_Data" / "jobless_claims_data.json")
        candidates.append(base / "jobless_claims_data.json")

    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _write_payload_with_snapshot(out_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Attach computed jobless snapshot to payload and write JSON to disk."""
    enriched = dict(payload)
    enriched["snapshot"] = build_jobless_snapshot(enriched)
    out_path.write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    return enriched


def run_cp2_pipeline(
    lookback_days: int = LOOKBACK_DAYS,
    output_path: Path = OUTPUT_FILE,
    refresh: bool = True,
    fallback_file: str = "",
) -> dict[str, Any]:
    """Fetch (optional), persist with snapshot, and evaluate CP2 Initial Jobless Claims."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}

    if not refresh:
        cache_path = _find_existing_cache(output_path, fallback_file)
        if cache_path is None:
            raise FileNotFoundError(
                f"Offline mode requested, but no existing claims cache found near {output_path}."
            )
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        payload = _write_payload_with_snapshot(output_path, payload)
    else:
        try:
            csv_text = fetch_csv(lookback_days=lookback_days)
            payload = parse(csv_text, lookback_days=lookback_days)
            if not payload:
                raise RuntimeError("No valid ICSA observations returned from FRED.")
            payload = _write_payload_with_snapshot(output_path, payload)
        except Exception as exc:
            cache_path = _find_existing_cache(output_path, fallback_file)
            if cache_path is not None:
                print(
                    f"Live ICSA fetch failed ({exc}). Falling back to cached {cache_path}."
                )
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                payload = _write_payload_with_snapshot(output_path, payload)
            else:
                raise

    return evaluate_cp2_jobless_claims(payload)


def format_jobless_snapshot_text(res: dict[str, Any]) -> str:
    """Format a human-readable snapshot summary for CLI output."""
    snap = res.get("snapshot") or {}
    if not snap.get("as_of"):
        return "Jobless Snapshot: No observations available."

    recent_str = ", ".join(
        f"{pt['date']}: {pt['claims_k']:.1f}K" for pt in (snap.get("recent_4_weeks") or [])
    )
    return (
        f"Jobless Snapshot (As of {snap['as_of']}): "
        f"Latest={snap['latest_claims']:,} ({snap['latest_claims_k']:.1f}K) | "
        f"WoW={snap['wow_change_k']:+.1f}K | "
        f"4w Avg={snap['four_week_avg_k']:.1f}K | "
        f"Window Range={snap['window_min_k']:.1f}K–{snap['window_max_k']:.1f}K | "
        f"Recent 4w=[{recent_str}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch & evaluate Gate 1 CP2 (Initial Jobless Claims / FRED ICSA)."
    )
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--fallback-file", type=str, default="")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip FRED request and read from an existing local JSON cache.",
    )
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else OUTPUT_FILE
    print(f"Running CP2 ({SERIES_ID}, {args.lookback_days}-day window)...")
    res = run_cp2_pipeline(
        lookback_days=args.lookback_days,
        output_path=out_path,
        refresh=not args.offline,
        fallback_file=args.fallback_file,
    )

    print(f"Checkpoint:      {res['checkpoint']} — {res['name']}")
    print(f"As Of Date:      {res['as_of']}")
    print(f"Status:          {res['status']} (Passed: {res['passed']})")
    print(
        f"Latest Claims:   {res['latest_claims']:,} ({res['latest_claims_k']:.1f}K) | "
        f"WoW: {res['weekly_change_k']:+.1f}K"
    )
    print(f"Rising Streak:   {res['rising_streak_weeks']} consecutive weeks")
    print(f"52w Mean / Std:  {res['mean_52w_k']}K / {res['std_52w_k']}K")
    print(f"52w Z-Score:     {res['z_score_52w']}σ")
    print(f"Summary:         {res['summary']}")
    print(format_jobless_snapshot_text(res))


if __name__ == "__main__":
    main()