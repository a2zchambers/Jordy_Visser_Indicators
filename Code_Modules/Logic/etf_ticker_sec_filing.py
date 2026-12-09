"""
etf_ticker_sec_filing.py
========================
Fetches SEC EDGAR `8-K`, `10-Q`, and `10-K` filings from the past two years
for the constituent tickers in `etf_top10.json` (matching `etfs_loaded`,
`unique_tickers`, and `rows`), aligned with `<PROJECT_ROOT>/Parsed_Data/etf_top10.json`.

QUICK SETUP & TROUBLESHOOTING (FOR BEGINNERS / NON-CODERS)
----------------------------------------------------------
1. Requirements:
   - Python 3.9+ is recommended.
   - Uses Python's standard library (`urllib`, `ssl`, `json`, `argparse`, `pathlib`,
     `time`, `datetime`), plus `certifi` when installed to prevent macOS SSL
     certificate errors. No extra package is strictly required to run.

2. Running the script:
   - Start small on one ETF or one ticker first to verify everything works:
       python3 Code_Modules/Logic/etf_ticker_sec_filing.py --etf XLE
       python3 Code_Modules/Logic/etf_ticker_sec_filing.py --ticker VLO
   - Run for all tickers in `etf_top10.json` (default: 8-K, 10-Q, 10-K over past 2 years):
       python3 Code_Modules/Logic/etf_ticker_sec_filing.py
   - Adjust lookback years, forms, or optional max count per ticker:
       python3 Code_Modules/Logic/etf_ticker_sec_filing.py --years 2 --forms 8-K,10-Q,10-K --limit 25

3. Common Troubleshooting:
   - FileNotFoundError for `etf_top10.json`:
     Defaults to `<PROJECT_ROOT>/Parsed_Data/etf_top10.json`. Pass
     `--input /full/path/to/etf_top10.json` if your file is in another folder.
   - SSL: CERTIFICATE_VERIFY_FAILED on macOS:
     This script automatically uses `certifi` CA certificates when available. If
     you still see SSL errors, run:
       python3 -m pip install --upgrade certifi
     or run `/Applications/Python 3.x/Install Certificates.command`.
   - HTTP 403 Forbidden from sec.gov:
     SEC EDGAR requires a declared `User-Agent` header in the format:
     `"YourAppName your_email@example.com"`
     Update `DEFAULT_SEC_USER_AGENT` below or pass `--user-agent`.
   - Foreign / non-US tickers (e.g., `2330.TW`, `0700.HK`, `SHEL.L`, `TTE.PA`):
     Local exchange tickers not listed directly in SEC `company_tickers.json`
     are recorded cleanly with `status: "not_found_in_sec_company_tickers"`
     rather than stopping the run.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import ssl
import time
from typing import Any
import urllib.error
import urllib.request

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None  # type: ignore[assignment]


try:
    ROOT_DIR = Path(__file__).resolve().parents[2]
except (NameError, IndexError):
    ROOT_DIR = Path.cwd()

DEFAULT_TOP10_PATH = ROOT_DIR / "Parsed_Data" / "etf_top10.json"
DEFAULT_OUT_PATH = ROOT_DIR / "Parsed_Data" / "etf_ticker_sec_filings.json"
DEFAULT_CACHE_DIR = ROOT_DIR / ".sec_cache"

DEFAULT_SEC_USER_AGENT = "ETFResearchDashboard research@example.com"
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/CIK{cik10}.json"

# SEC fair access recommends <= 10 requests/sec; 0.13s (~7.7 req/sec) is safe.
MIN_REQUEST_INTERVAL_SEC = 0.13
DEFAULT_FORMS = ["8-K", "10-Q", "10-K"]
LOOKBACK_YEARS = 2


def _build_ssl_context() -> ssl.SSLContext:
    """Create an SSLContext using `certifi` when available, falling back to system defaults."""
    if certifi is not None:
        try:
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            pass
    return ssl.create_default_context()


def compute_cutoff_date(years: int = LOOKBACK_YEARS, reference_date: date | None = None) -> str:
    """Return an ISO date string (`YYYY-MM-DD`) `years` back from `reference_date`."""
    if years < 0:
        raise ValueError("years must be a non-negative integer.")
    ref = reference_date or datetime.now(timezone.utc).date()
    target_year = ref.year - years
    try:
        cutoff = date(target_year, ref.month, ref.day)
    except ValueError:
        # Handle Feb 29 on non-leap target years by stepping back to Feb 28
        cutoff = date(target_year, 2, 28)
    return cutoff.isoformat()


class SecEdgarClient:
    """Lightweight, rate-limited SEC EDGAR client with optional local JSON caching."""

    def __init__(
        self,
        user_agent: str = DEFAULT_SEC_USER_AGENT,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        min_interval_sec: float = MIN_REQUEST_INTERVAL_SEC,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                'SEC_USER_AGENT must include an app name and contact email, '
                'e.g. "MyResearchTool contact@example.com".'
            )
        self.user_agent = user_agent.strip()
        self.cache_dir = cache_dir
        self.use_cache = use_cache and (cache_dir is not None)
        self.min_interval_sec = min_interval_sec
        self._last_request_ts = 0.0
        self._ssl_context = ssl_context or _build_ssl_context()

        if self.use_cache and self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    def fetch_json(self, url: str, cache_key: str | None = None, max_retries: int = 3) -> Any:
        """Fetch JSON from SEC EDGAR with caching, throttling, SSL support, and retries."""
        cache_file: Path | None = None
        if self.use_cache and self.cache_dir is not None and cache_key:
            safe_name = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in cache_key)
            cache_file = self.cache_dir / f"{safe_name}.json"
            if cache_file.exists():
                try:
                    return json.loads(cache_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass  # Re-fetch if cache file was corrupted/incomplete

        headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "identity",
        }

        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            self._throttle()
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=30, context=self._ssl_context) as resp:
                    self._last_request_ts = time.monotonic()
                    raw_text = resp.read().decode("utf-8")
                    data = json.loads(raw_text)
                if cache_file is not None:
                    cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
                return data
            except urllib.error.HTTPError as exc:
                self._last_request_ts = time.monotonic()
                last_err = exc
                if exc.code in (403, 404):
                    raise
                time.sleep(0.5 * attempt)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ssl.SSLError) as exc:
                self._last_request_ts = time.monotonic()
                last_err = exc
                time.sleep(0.5 * attempt)

        raise RuntimeError(f"Failed to fetch JSON from {url} after {max_retries} attempts: {last_err}")


def resolve_etf_top10_path(json_path: Path = DEFAULT_TOP10_PATH) -> Path:
    """Resolve `etf_top10.json` using ROOT_DIR/Parsed_Data first, then fallback paths."""
    if json_path.is_absolute():
        if json_path.exists() and json_path.is_file():
            return json_path.resolve()
        raise FileNotFoundError(f"Could not find input JSON file: '{json_path}'.")

    candidates: list[Path] = [
        ROOT_DIR / "Parsed_Data" / json_path.name,
        json_path,
        Path.cwd() / json_path,
        Path.cwd() / "Parsed_Data" / json_path.name,
        ROOT_DIR / json_path,
    ]

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()

    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find input JSON file: '{json_path}'.\n"
        f"Searched locations:\n  - {searched}"
    )


def load_etf_top10(json_path: Path = DEFAULT_TOP10_PATH) -> dict[str, Any]:
    """Load and validate `etf_top10.json`."""
    resolved_path = resolve_etf_top10_path(json_path)
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "rows" not in data:
        raise ValueError(f"{resolved_path} does not match expected etf_top10.json structure.")
    return data


def build_ticker_to_cik_map(client: SecEdgarClient) -> dict[str, dict[str, str]]:
    """
    Download SEC `company_tickers.json` and build a lookup keyed by uppercase ticker.
    Also handles common hyphen/dot ticker variants (e.g., BRK-B -> BRK.B / BRKB).
    """
    raw = client.fetch_json(COMPANY_TICKERS_URL, cache_key="company_tickers")
    ticker_map: dict[str, dict[str, str]] = {}

    entries = raw.values() if isinstance(raw, dict) else raw
    for item in entries:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("ticker", "")).strip().upper()
        cik_raw = item.get("cik_str")
        title = str(item.get("title", "")).strip()
        if not sym or cik_raw is None:
            continue

        cik10 = str(cik_raw).zfill(10)
        record = {
            "cik_10": cik10,
            "cik_int": str(int(cik10)),
            "sec_title": title,
            "matched_ticker": sym,
        }
        ticker_map.setdefault(sym, record)

        compact = sym.replace("-", "").replace(".", "")
        ticker_map.setdefault(compact, record)
        dotted = sym.replace("-", ".")
        ticker_map.setdefault(dotted, record)

    return ticker_map


def resolve_cik(ticker: str, ticker_map: dict[str, dict[str, str]]) -> dict[str, str] | None:
    """Resolve a ticker symbol from `etf_top10.json` to an SEC CIK record if available."""
    t = ticker.strip().upper()
    candidates = [
        t,
        t.replace("-", "."),
        t.replace("-", ""),
        t.replace(".", "-"),
        t.replace(".", ""),
    ]
    for cand in candidates:
        if cand in ticker_map:
            return ticker_map[cand]
    return None


def extract_recent_filings(
    submissions_json: dict[str, Any],
    forms_filter: set[str] | None = None,
    cutoff_filing_date: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """
    Extract matching filings from a company's EDGAR submissions JSON.
    Filters by form type and `filing_date >= cutoff_filing_date` (`YYYY-MM-DD`),
    then applies an optional `limit`.
    """
    recent = (submissions_json.get("filings") or {}).get("recent") or {}
    accession_list = recent.get("accessionNumber") or []
    filing_date_list = recent.get("filingDate") or []
    report_date_list = recent.get("reportDate") or []
    form_list = recent.get("form") or []
    primary_doc_list = recent.get("primaryDocument") or []
    primary_desc_list = recent.get("primaryDocDescription") or []

    cik_raw = str(submissions_json.get("cik") or "").lstrip("0") or "0"
    total_rows = len(form_list)
    results: list[dict[str, Any]] = []

    for idx in range(total_rows):
        form = str(form_list[idx] or "").strip().upper()
        if forms_filter and form not in forms_filter:
            continue

        filing_date = str(filing_date_list[idx] or "").strip()
        if cutoff_filing_date and filing_date < cutoff_filing_date:
            continue

        acc = str(accession_list[idx] or "").strip()
        acc_nodash = acc.replace("-", "")
        primary_doc = str(primary_doc_list[idx] or "").strip()
        report_date = str(report_date_list[idx] or "").strip()
        doc_desc = str(primary_desc_list[idx] or "").strip() if idx < len(primary_desc_list) else ""

        doc_url = None
        if acc_nodash and primary_doc:
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_raw}/{acc_nodash}/{primary_doc}"

        results.append(
            {
                "form": form,
                "filing_date": filing_date,
                "report_date": report_date,
                "accession_number": acc,
                "primary_document": primary_doc,
                "description": doc_desc,
                "document_url": doc_url,
            }
        )

        if limit is not None and len(results) >= limit:
            break

    return results


def build_ticker_filing_records(
    etf_data: dict[str, Any],
    client: SecEdgarClient,
    etf_filter: str | None = None,
    ticker_filter: str | None = None,
    forms_filter: set[str] | None = None,
    cutoff_filing_date: str | None = None,
    limit_per_ticker: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Step 1: Select target tickers from `etf_top10.json` (respecting ETF/ticker filters).
    Step 2: Map each unique ticker to its SEC CIK and fetch recent submissions.
    Step 3: Extract matching SEC filings within the lookback window and attach ETF context.
    """
    rows: list[dict[str, Any]] = etf_data.get("rows") or []
    loaded_etfs: set[str] = {str(e).upper() for e in (etf_data.get("etfs_loaded") or [])}

    ticker_etf_context: dict[str, list[dict[str, Any]]] = {}
    ordered_tickers: list[str] = []

    for r in rows:
        if not isinstance(r, dict):
            continue
        etf_sym = str(r.get("etf") or "").strip().upper()
        ticker_sym = str(r.get("ticker") or "").strip().upper()
        if not ticker_sym:
            continue
        if loaded_etfs and etf_sym and etf_sym not in loaded_etfs:
            continue
        if etf_filter and etf_sym != etf_filter.strip().upper():
            continue
        if ticker_filter and ticker_sym != ticker_filter.strip().upper():
            continue

        if ticker_sym not in ticker_etf_context:
            ordered_tickers.append(ticker_sym)
            ticker_etf_context[ticker_sym] = []

        ticker_etf_context[ticker_sym].append(
            {
                "etf": etf_sym,
                "category": r.get("category"),
                "rank": r.get("rank"),
                "weight_pct": r.get("weight_pct"),
                "company": r.get("company"),
            }
        )

    if ticker_filter and not ordered_tickers:
        tf = ticker_filter.strip().upper()
        for u in etf_data.get("unique_tickers") or []:
            if str(u).strip().upper() == tf:
                ordered_tickers.append(tf)
                ticker_etf_context[tf] = []
                break

    ticker_map = build_ticker_to_cik_map(client)

    ticker_records: list[dict[str, Any]] = []
    matched_count = 0
    unmatched_count = 0
    error_count = 0

    for ticker in ordered_tickers:
        cik_info = resolve_cik(ticker, ticker_map)
        contexts = ticker_etf_context.get(ticker, [])
        company_name = contexts[0].get("company") if contexts else None

        if not cik_info:
            unmatched_count += 1
            ticker_records.append(
                {
                    "ticker": ticker,
                    "company": company_name,
                    "cik_10": None,
                    "sec_entity_name": None,
                    "status": "not_found_in_sec_company_tickers",
                    "etf_exposures": contexts,
                    "filings_count": 0,
                    "filings": [],
                }
            )
            continue

        cik10 = cik_info["cik_10"]
        sub_url = SUBMISSIONS_URL_TEMPLATE.format(cik10=cik10)

        try:
            submissions_json = client.fetch_json(sub_url, cache_key=f"submissions_{cik10}")
            filings = extract_recent_filings(
                submissions_json=submissions_json,
                forms_filter=forms_filter,
                cutoff_filing_date=cutoff_filing_date,
                limit=limit_per_ticker,
            )
            matched_count += 1
            ticker_records.append(
                {
                    "ticker": ticker,
                    "company": company_name,
                    "cik_10": cik10,
                    "sec_entity_name": submissions_json.get("name") or cik_info.get("sec_title"),
                    "sic": submissions_json.get("sic"),
                    "sic_description": submissions_json.get("sicDescription"),
                    "status": "ok",
                    "etf_exposures": contexts,
                    "filings_count": len(filings),
                    "filings": filings,
                }
            )
        except Exception as exc:
            error_count += 1
            ticker_records.append(
                {
                    "ticker": ticker,
                    "company": company_name,
                    "cik_10": cik10,
                    "sec_entity_name": cik_info.get("sec_title"),
                    "status": f"error: {exc}",
                    "etf_exposures": contexts,
                    "filings_count": 0,
                    "filings": [],
                }
            )

    summary = {
        "etf_top10_as_of": etf_data.get("as_of"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff_filing_date": cutoff_filing_date,
        "etf_filter": etf_filter.upper() if etf_filter else None,
        "ticker_filter": ticker_filter.upper() if ticker_filter else None,
        "forms_filter": sorted(forms_filter) if forms_filter else None,
        "limit_per_ticker": limit_per_ticker,
        "target_ticker_count": len(ordered_tickers),
        "matched_sec_filers": matched_count,
        "unmatched_tickers": unmatched_count,
        "fetch_errors": error_count,
        "total_filings_returned": sum(item["filings_count"] for item in ticker_records),
    }

    return ticker_records, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch 8-K, 10-Q, and 10-K SEC EDGAR filings from the past two years for etf_top10.json tickers."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_TOP10_PATH,
        help=f"Path to etf_top10.json (default: {DEFAULT_TOP10_PATH})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help=f"Output JSON file path (default: {DEFAULT_OUT_PATH})",
    )
    parser.add_argument(
        "--etf",
        type=str,
        default=None,
        help="Optional ETF symbol filter (e.g., XLE, XLK, SPY)",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Optional single ticker filter (e.g., VLO, NVDA, AAPL)",
    )
    parser.add_argument(
        "--forms",
        type=str,
        default=",".join(DEFAULT_FORMS),
        help="Comma-separated SEC form types to include, or 'ALL' (default: 8-K,10-Q,10-K)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=LOOKBACK_YEARS,
        help=f"Number of years back from today to include by filing date (default: {LOOKBACK_YEARS})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max filings per ticker after form and date filtering (default: unlimited)",
    )
    parser.add_argument(
        "--user-agent",
        type=str,
        default=DEFAULT_SEC_USER_AGENT,
        help='SEC User-Agent header ("AppName email@domain.com")',
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directory for caching SEC JSON responses (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading/writing the local SEC cache",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    forms_filter: set[str] | None = None
    if args.forms and args.forms.strip().upper() != "ALL":
        forms_filter = {f.strip().upper() for f in args.forms.split(",") if f.strip()}

    cutoff_date = compute_cutoff_date(years=args.years)

    etf_data = load_etf_top10(args.input)
    client = SecEdgarClient(
        user_agent=args.user_agent,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
    )

    records, summary = build_ticker_filing_records(
        etf_data=etf_data,
        client=client,
        etf_filter=args.etf,
        ticker_filter=args.ticker,
        forms_filter=forms_filter,
        cutoff_filing_date=cutoff_date,
        limit_per_ticker=args.limit,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output_payload = {
        "summary": summary,
        "tickers": records,
    }
    args.out.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    print(
        f"Done (since {cutoff_date}) | Tickers: {summary['target_ticker_count']} | "
        f"Matched SEC: {summary['matched_sec_filers']} | "
        f"Unmatched: {summary['unmatched_tickers']} | "
        f"Filings: {summary['total_filings_returned']} | "
        f"Saved to: {args.out}"
    )


if __name__ == "__main__":
    main()