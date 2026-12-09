"""
etf_ticker_ir.py
================
Discovers official Investor Relations (IR) pages and high-signal document links
(presentations, earnings releases, transcripts, PDFs) for tickers in `etf_top10.json`.

QUICK SETUP & TROUBLESHOOTING (FOR BEGINNERS / NON-CODERS)
----------------------------------------------------------
1. Install dependencies (if not already installed):
      pip install beautifulsoup4 certifi

2. Test on ONE ETF or ONE ticker first:
      python3 Code_Modules/Logic/etf_ticker_ir.py --etf XLE
      python3 Code_Modules/Logic/etf_ticker_ir.py --ticker VLO

3. Common Troubleshooting:
   - Empty links list on a valid IR page: Some IR sites render tables with
     JavaScript after page load. Start by saving the discovered page URLs and
     direct `.pdf` links, and add known IR URLs to `KNOWN_IR_URLS` below.
   - Timeout or blocked request: Increase `--timeout` (e.g., `--timeout 20`) or
     adjust `--delay` (e.g., `--delay 0.5`) so you don't hit sites too fast.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import ssl
import time
from typing import Any
from urllib.parse import urljoin, urlparse
import urllib.request

from bs4 import BeautifulSoup

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None  # type: ignore[assignment]

try:
    ROOT_DIR = Path(__file__).resolve().parents[2]
except (NameError, IndexError):
    ROOT_DIR = Path.cwd()

DEFAULT_TOP10_PATH = ROOT_DIR / "Parsed_Data" / "etf_top10.json"
DEFAULT_SEC_FILINGS_PATH = ROOT_DIR / "Parsed_Data" / "etf_ticker_sec_filings.json"
DEFAULT_OUT_PATH = ROOT_DIR / "Parsed_Data" / "etf_ticker_ir_links.json"
DEFAULT_CACHE_DIR = ROOT_DIR / ".ir_cache"

KNOWN_IR_URLS: dict[str, str] = {
    "VLO": "https://investor.valero.com/",
    "XOM": "https://ir.exxonmobil.com/",
    "CVX": "https://www.chevron.com/investors",
    "AAPL": "https://investor.apple.com/",
    "MSFT": "https://www.microsoft.com/en-us/investor",
    "NVDA": "https://investor.nvidia.com/",
    "2330.TW": "https://investor.tsmc.com/english",
    "SHEL.L": "https://www.shell.com/investors.html",
}

KEYWORDS = [
    "investor", "presentation", "transcript", "earnings",
    "webcast", "slides", "quarter", "q1", "q2", "q3", "q4",
    "annual-report", "fact-sheet", "factsheet", "release",
]


def _build_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        try:
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            pass
    return ssl.create_default_context()


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists() and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def fetch_html(url: str, ssl_ctx: ssl.SSLContext, timeout: int = 12) -> str | None:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
            raw = resp.read()
            return raw.decode("utf-8", errors="ignore")
    except Exception:
        return None


def candidate_ir_urls(ticker: str, sec_cache_dir: Path, sec_filings_data: dict[str, Any] | None) -> list[str]:
    urls: list[str] = []
    t = ticker.strip().upper()

    if t in KNOWN_IR_URLS:
        urls.append(KNOWN_IR_URLS[t])

    # Check cached SEC submissions JSON for company website if available
    if sec_filings_data:
        for item in sec_filings_data.get("tickers") or []:
            if str(item.get("ticker", "")).upper() == t and item.get("cik_10"):
                sub_file = sec_cache_dir / f"submissions_{item['cik_10']}.json"
                if sub_file.exists():
                    try:
                        sub = json.loads(sub_file.read_text(encoding="utf-8"))
                        site = str(sub.get("website") or "").strip()
                        if site:
                            if not site.startswith("http"):
                                site = f"https://{site}"
                            parsed = urlparse(site)
                            host = parsed.netloc.replace("www.", "")
                            if host:
                                urls.extend([
                                    f"https://investor.{host}/",
                                    f"https://ir.{host}/",
                                    f"https://www.{host}/investors",
                                    f"https://www.{host}/investor-relations",
                                    site,
                                ])
                    except Exception:
                        pass
                break

    # Deduplicate while preserving order
    return list(dict.fromkeys(u for u in urls if u))


def classify_link(url: str, title: str) -> str:
    combined = f"{url} {title}".lower()
    if "transcript" in combined:
        return "transcript"
    if "presentation" in combined or "slides" in combined or "investor-day" in combined or "investor day" in combined:
        return "presentation"
    if "earnings" in combined or "release" in combined or "quarter" in combined:
        return "earnings_or_release"
    if url.lower().endswith(".pdf"):
        return "pdf_document"
    return "ir_page_or_link"


def extract_ir_links(base_url: str, html: str) -> list[dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, str]] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "javascript:")):
            continue
        full_url = urljoin(base_url, href)
        title = " ".join(a.get_text(" ", strip=True).split())
        combined = f"{full_url} {title}".lower()

        is_interesting = full_url.lower().endswith((".pdf", ".pptx", ".ppt")) or any(
            kw in combined for kw in KEYWORDS
        )
        if is_interesting and full_url not in seen:
            seen.add(full_url)
            results.append({
                "title": title[:160] or "Untitled Link",
                "doc_category": classify_link(full_url, title),
                "url": full_url,
            })

    return results[:25]  # Keep top 25 candidate links per page initially


def collect_target_tickers(etf_data: dict[str, Any], etf_filter: str | None, ticker_filter: str | None) -> list[str]:
    rows = etf_data.get("rows") or []
    tickers: list[str] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        etf_sym = str(r.get("etf") or "").strip().upper()
        t_sym = str(r.get("ticker") or "").strip().upper()
        if not t_sym:
            continue
        if etf_filter and etf_sym != etf_filter.strip().upper():
            continue
        if ticker_filter and t_sym != ticker_filter.strip().upper():
            continue
        if t_sym not in tickers:
            tickers.append(t_sym)

    if ticker_filter and not tickers:
        tf = ticker_filter.strip().upper()
        for u in etf_data.get("unique_tickers") or []:
            if str(u).strip().upper() == tf:
                tickers.append(tf)
                break

    return tickers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover IR URLs and document links for etf_top10.json tickers.")
    parser.add_argument("--input", type=Path, default=DEFAULT_TOP10_PATH)
    parser.add_argument("--sec-filings", type=Path, default=DEFAULT_SEC_FILINGS_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--etf", type=str, default=None)
    parser.add_argument("--ticker", type=str, default=None)
    parser.add_argument("--delay", type=float, default=0.35)
    parser.add_argument("--timeout", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    etf_data = json.loads(args.input.read_text(encoding="utf-8"))
    sec_filings_data = load_json_if_exists(args.sec_filings)
    sec_cache_dir = ROOT_DIR / ".sec_cache"

    tickers = collect_target_tickers(etf_data, args.etf, args.ticker)
    ssl_ctx = _build_ssl_context()

    records: list[dict[str, Any]] = []
    for idx, ticker in enumerate(tickers, start=1):
        candidates = candidate_ir_urls(ticker, sec_cache_dir, sec_filings_data)
        working_url: str | None = None
        links: list[dict[str, str]] = []

        for cand in candidates:
            time.sleep(args.delay)
            html = fetch_html(cand, ssl_ctx=ssl_ctx, timeout=args.timeout)
            if html:
                working_url = cand
                (args.cache_dir / f"{ticker}.html").write_text(html, encoding="utf-8")
                links = extract_ir_links(cand, html)
                break

        records.append({
            "ticker": ticker,
            "candidate_urls_checked": candidates,
            "resolved_ir_url": working_url,
            "status": "ok" if working_url else "no_ir_page_resolved",
            "links_found": len(links),
            "links": links,
        })
        print(f"[{idx}/{len(tickers)}] {ticker}: {'OK -> ' + working_url if working_url else 'not resolved'} ({len(links)} links)")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "etf_filter": args.etf.upper() if args.etf else None,
        "ticker_filter": args.ticker.upper() if args.ticker else None,
        "total_tickers": len(records),
        "resolved_count": sum(1 for r in records if r["status"] == "ok"),
        "tickers": records,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved IR discovery results to {args.out}")


if __name__ == "__main__":
    main()