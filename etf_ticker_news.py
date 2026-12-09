"""
etf_ticker_news.py — Standalone yfinance news fetcher, full-article web scraper,
noise filter, recency classifier, company/industry signal interpreter,
macro/industry/company scope classifier, scraped SEC EDGAR 10-K / 10-Q / 8-K
report summarizer, and separate per-article summary columns (Article 1 Summary,
Article 2 Summary, Article 3 Summary) with top source labels (10K, 10Q, 8K, News)
driven by etf_top10.json.

================================================================================
BEGINNER SETUP & TROUBLESHOOTING NOTES (FOR NON-CODERS / NEW SETUPS)
================================================================================
1. Where this file lives:
   - Expected path: <PROJECT_ROOT>/Code_Modules/Logic/etf_ticker_news.py
   - Expected top-10 holdings JSON: <PROJECT_ROOT>/Parsed_Data/etf_top10.json
   - Optional saved SEC filings JSON: <PROJECT_ROOT>/Parsed_Data/etf_ticker_sec_filings.json

2. Installing required packages:
   - Open Terminal (Mac) or Command Prompt / PowerShell (Windows), go to your
     project folder, and run:
       pip install yfinance streamlit pandas certifi

3. Common issues & quick fixes:
   - "No module named 'yfinance'": Make sure your virtual environment or
     interpreter matches the one where you ran `pip install yfinance`.
   - Paywalled or bot-protected publishers (e.g., WSJ, Bloomberg, Barrons):
     Some publishers block automated requests (HTTP 401/403) or return only a
     short teaser. In those cases, `article_scrape_status` records the reason and
     the classifier falls back cleanly to the yfinance title + summary.
   - Missing or broken URLs from yfinance: `sanitize_url()` checks that a URL
     starts with http:// or https:// and returns `None` otherwise so bad links
     do not break tables or UI components.
================================================================================

Run directly to test:
  python Code_Modules/Logic/etf_ticker_news.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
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
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]

try:
    ROOT_DIR = Path(__file__).resolve().parents[2]
except (NameError, IndexError):
    ROOT_DIR = Path.cwd()

DEFAULT_TOP10_PATH = ROOT_DIR / "Parsed_Data" / "etf_top10.json"
DEFAULT_SEC_FILINGS_PATH = ROOT_DIR / "Parsed_Data" / "etf_ticker_sec_filings.json"
DEFAULT_SEC_CACHE_DIR = ROOT_DIR / ".sec_cache"
DEFAULT_NEWS_CACHE_DIR = ROOT_DIR / ".news_cache"
DEFAULT_SEC_USER_AGENT = "ETFResearchDashboard research@example.com"
DEFAULT_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)
MIN_SEC_REQUEST_INTERVAL_SEC = 0.13
MIN_NEWS_REQUEST_INTERVAL_SEC = 0.35
DEFAULT_MAX_SCRAPES_PER_FORM = 2
DEFAULT_MAX_SCRAPE_CHARS = 45_000
DEFAULT_MAX_ARTICLE_CHARS = 12_000

_SKIP_TAGS = {"script", "style", "head", "noscript"}
_ARTICLE_CHROME_TAGS = {"script", "style", "head", "noscript", "nav", "footer", "aside", "form", "button"}
_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "li",
    "tr",
    "td",
    "th",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "header",
    "footer",
    "table",
}
_BOILERPLATE_PARAGRAPH_PHRASES = (
    "cookie",
    "privacy policy",
    "terms of service",
    "terms of use",
    "all rights reserved",
    "subscribe now",
    "sign in to read",
    "create a free account",
    "advertisement",
    "enable javascript",
)
_ITEM_8K_PATTERN = re.compile(
    r"\bItem\s+(\d+\.\d{2})\s*[:.\-–—]?\s*([A-Za-z][A-Za-z0-9 ,/&()\-]{2,90})?",
    re.IGNORECASE,
)
_Q10_KEYWORDS = (
    "revenue",
    "net sales",
    "operating income",
    "operating loss",
    "net income",
    "net loss",
    "gross margin",
    "operating margin",
    "cash flows",
    "operating activities",
    "liquidity",
    "outlook",
    "guidance",
    "quarter",
)
_E8K_KEYWORDS = (
    "results of operations",
    "financial condition",
    "earnings",
    "revenue",
    "net income",
    "agreement",
    "dividend",
    "guidance",
    "chief executive",
    "chief financial",
    "director",
    "officer",
    "acquisition",
    "restructuring",
    "completed",
    "announced",
)

_JUNK_PHRASES = (
    "stocks to buy",
    "stocks to watch",
    "best stocks",
    "top stocks",
    "why is",
    "why did",
    "what to know before",
    "should you buy",
    "should you sell",
    "millionaire",
    "retirement portfolio",
    "dividend aristocrats",
    "market wrap",
    "stock market today",
)

_JUNK_REGEX = re.compile(r"\b(\d+\s+(stocks|etfs|reasons|things|ways)\b|top\s+\d+\b)", re.IGNORECASE)

_CATALYST_PATTERNS: dict[str, tuple[str, ...]] = {
    "earnings_guidance": (
        "earnings", "eps", "revenue", "guidance", "outlook", "forecast",
        "quarter", "q1", "q2", "q3", "q4", "beat", "beats", "missed", "misses",
    ),
    "macro_rates_credit": (
        "fed", "fomc", "treasury", "yield", "yields", "inflation", "cpi", "ppi",
        "jobless", "claims", "credit spread", "spreads", "rate cut", "rate hike", "gdp",
    ),
    "ma_capital": (
        "acquire", "acquisition", "merger", "buyback", "repurchase", "dividend",
        "ipo", "spinoff", "spin-off", "offering", "debt", "balance sheet",
    ),
    "product_demand": (
        "launch", "launches", "ai", "capex", "demand", "backlog", "contract",
        "pricing", "margin", "margins", "shipment", "shipments", "cloud",
    ),
    "analyst_regulatory": (
        "upgrade", "upgrades", "downgrade", "downgrades", "price target",
        "sec", "fda", "antitrust", "lawsuit", "tariff", "tariffs", "regulation", "approval",
    ),
}

MACRO_SIGNAL_BUCKETS: dict[str, tuple[str, ...]] = {
    "rates_yields": (
        "fed", "fomc", "treasury", "yield", "yields", "rate cut", "rate cuts",
        "rate hike", "rate hikes", "10y", "2s10s", "mortgage", "interest rate",
    ),
    "inflation_prices": (
        "inflation", "cpi", "ppi", "pricing power", "tariff", "tariffs", "wage", "wages", "disinflation",
    ),
    "credit_liquidity": (
        "credit spread", "spreads", "baa", "liquidity", "default", "defaults",
        "delinquency", "delinquencies", "charge-off", "charge-offs", "refinancing", "cmbs",
    ),
    "labor_growth": (
        "jobless", "claims", "payrolls", "unemployment", "gdp", "recession",
        "economic growth", "pmi", "ism", "labor market",
    ),
}

INDUSTRY_SIGNAL_BUCKETS: dict[str, tuple[str, ...]] = {
    "Semiconductors": (
        "semiconductor", "semiconductors", "chip", "chips", "hbm", "dram", "nand",
        "foundry", "wafer", "soxx", "silicon",
    ),
    "Technology / Software / AI": (
        "software", "cloud", "hyperscaler", "ai capex", "data center", "enterprise it", "xlk", "saas",
    ),
    "Financials / Banking": (
        "bank", "banks", "net interest margin", "nim", "loan growth", "investment banking", "xlf", "capital markets",
    ),
    "Energy": (
        "oil", "crude", "wti", "brent", "refining", "crack spread", "opec", "lng", "natural gas", "xle",
    ),
    "Health Care": (
        "biotech", "pharma", "drug", "fda", "clinical", "medicare", "mlr", "xlv", "healthcare",
    ),
    "Industrials": (
        "aerospace", "defense", "freight", "rail", "industrial", "backlog", "reshoring", "xli", "manufacturing",
    ),
    "Consumer Discretionary": (
        "retail", "consumer spending", "same-store", "auto", "housing", "e-commerce", "xly", "discretionary",
    ),
    "Consumer Staples": (
        "staples", "grocery", "household", "private label", "xlp",
    ),
    "Utilities": (
        "utility", "utilities", "power load", "grid", "regulated roe", "xlu",
    ),
    "Real Estate": (
        "reit", "cap rate", "noi", "occupancy", "cmbs", "xlre", "real estate",
    ),
    "Communication Services": (
        "ad spend", "advertising", "streaming", "telecom", "xlc",
    ),
    "Materials": (
        "copper", "steel", "chemicals", "mining", "materials", "xlb",
    ),
}

_BULL_WORDS = {
    "beat", "beats", "surge", "surges", "soar", "soars", "rally", "rallies",
    "upgrade", "upgrades", "raised", "raises", "strong", "growth", "profit",
    "record", "expand", "expands", "approval", "approved", "buyback",
}

_BEAR_WORDS = {
    "miss", "misses", "missed", "drop", "drops", "plunge", "plunges", "slump",
    "downgrade", "downgrades", "cut", "cuts", "lowered", "weak", "slowdown",
    "warning", "warns", "loss", "losses", "lawsuit", "investigation", "tariff",
}

_COMPANY_STOPWORDS = {
    "inc", "corp", "corporation", "company", "co", "group", "holdings",
    "holding", "ltd", "llc", "plc", "nv", "ag", "sa", "the", "and",
}


class _HtmlTextExtractor(HTMLParser):
    """Lightweight HTML-to-readable-text parser using only the Python standard library."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines: list[str] = []
        for line in raw.splitlines():
            cleaned = re.sub(r"\s+", " ", line).strip()
            if cleaned:
                lines.append(cleaned)
        return "\n".join(lines)


class _ArticleParagraphExtractor(HTMLParser):
    """Extracts narrative `<p>` paragraphs while ignoring navigation, footers, scripts, and ads."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_p = False
        self._in_article = 0
        self._current_p: list[str] = []
        self.article_paragraphs: list[str] = []
        self.all_paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _ARTICLE_CHROME_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("article", "main"):
            self._in_article += 1
        elif t == "p":
            self._in_p = True
            self._current_p = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _ARTICLE_CHROME_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in ("article", "main") and self._in_article > 0:
            self._in_article -= 1
        elif t == "p" and self._in_p:
            self._in_p = False
            para = re.sub(r"\s+", " ", "".join(self._current_p)).strip()
            self._current_p = []
            if len(para) >= 45:
                low = para.lower()
                if not any(bp in low for bp in _BOILERPLATE_PARAGRAPH_PHRASES):
                    self.all_paragraphs.append(para)
                    if self._in_article > 0:
                        self.article_paragraphs.append(para)

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_p and data:
            self._current_p.append(data)

    def get_paragraphs(self) -> list[str]:
        chosen = self.article_paragraphs if len(self.article_paragraphs) >= 2 else self.all_paragraphs
        deduped: list[str] = []
        seen: set[str] = set()
        for p in chosen:
            if p not in seen:
                seen.add(p)
                deduped.append(p)
        return deduped


def _build_ssl_context() -> ssl.SSLContext:
    """Create an SSLContext using `certifi` when available, falling back to system defaults."""
    if certifi is not None:
        try:
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            pass
    return ssl.create_default_context()


class NewsArticleScraperClient:
    """Rate-limited, locally cached HTTP scraper for fetching full news article pages."""

    def __init__(
        self,
        user_agent: str = DEFAULT_BROWSER_USER_AGENT,
        cache_dir: Path | None = DEFAULT_NEWS_CACHE_DIR,
        use_cache: bool = True,
        min_interval_sec: float = MIN_NEWS_REQUEST_INTERVAL_SEC,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.user_agent = (user_agent or DEFAULT_BROWSER_USER_AGENT).strip()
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

    def _cache_file_for_url(self, url: str) -> Path | None:
        if not (self.use_cache and self.cache_dir is not None and url):
            return None
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"article_{digest}.json"

    def scrape_url(self, url: str, max_chars: int = DEFAULT_MAX_ARTICLE_CHARS) -> dict[str, Any]:
        """
        Fetch a news article URL, extract narrative paragraphs, and return:
          - scrape_status: 'ok' | 'blocked_or_paywalled' | 'short_or_empty' | 'error: ...'
          - paragraphs: list[str]
          - full_text: str (capped at `max_chars`)
          - highlights: list[str] (top substantive paragraphs)
        """
        clean_url = sanitize_url(url)
        if not clean_url:
            return {
                "scrape_status": "missing_url",
                "paragraphs": [],
                "full_text": "",
                "highlights": [],
            }

        cache_file = self._cache_file_for_url(clean_url)
        if cache_file is not None and cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and "scrape_status" in cached:
                    return cached
            except Exception:
                pass

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        self._throttle()
        req = urllib.request.Request(clean_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15, context=self._ssl_context) as resp:
                self._last_request_ts = time.monotonic()
                content_type = str(resp.headers.get("Content-Type") or "").lower()
                if "html" not in content_type and "text" not in content_type and content_type != "":
                    result = {
                        "scrape_status": f"unsupported_content_type:{content_type}",
                        "paragraphs": [],
                        "full_text": "",
                        "highlights": [],
                    }
                else:
                    raw_html = resp.read(1_500_000).decode("utf-8", errors="ignore")
                    parser = _ArticleParagraphExtractor()
                    parser.feed(raw_html)
                    parser.close()
                    paragraphs = parser.get_paragraphs()
                    joined = "\n\n".join(paragraphs)[:max_chars]

                    if len(joined) < 120:
                        result = {
                            "scrape_status": "short_or_empty",
                            "paragraphs": paragraphs[:3],
                            "full_text": joined,
                            "highlights": paragraphs[:2],
                        }
                    else:
                        result = {
                            "scrape_status": "ok",
                            "paragraphs": paragraphs[:15],
                            "full_text": joined,
                            "highlights": paragraphs[:3],
                        }
        except urllib.error.HTTPError as exc:
            self._last_request_ts = time.monotonic()
            status = "blocked_or_paywalled" if exc.code in (401, 403, 429) else f"http_error_{exc.code}"
            result = {
                "scrape_status": status,
                "paragraphs": [],
                "full_text": "",
                "highlights": [],
            }
        except Exception as exc:
            self._last_request_ts = time.monotonic()
            result = {
                "scrape_status": f"error: {exc}",
                "paragraphs": [],
                "full_text": "",
                "highlights": [],
            }

        if cache_file is not None:
            try:
                cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
            except OSError:
                pass

        return result


class SecReportScraperClient:
    """Rate-limited SEC EDGAR document fetcher with local cache for 10-K / 10-Q / 8-K scraping."""

    def __init__(
        self,
        user_agent: str = DEFAULT_SEC_USER_AGENT,
        cache_dir: Path | None = DEFAULT_SEC_CACHE_DIR,
        use_cache: bool = True,
        min_interval_sec: float = MIN_SEC_REQUEST_INTERVAL_SEC,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.user_agent = (user_agent or DEFAULT_SEC_USER_AGENT).strip()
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

    def _cache_path(self, cache_key: str, ext: str) -> Path | None:
        if not (self.use_cache and self.cache_dir is not None and cache_key):
            return None
        safe_name = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in cache_key)
        return self.cache_dir / f"{safe_name}.{ext.lstrip('.')}"

    def fetch_text(
        self,
        url: str,
        cache_key: str | None = None,
        max_bytes: int = 2_000_000,
        max_retries: int = 3,
    ) -> str:
        """Fetch SEC filing HTML/text with caching, throttling, and byte cap."""
        cache_file = self._cache_path(cache_key, "txt") if cache_key else None
        if cache_file is not None and cache_file.exists():
            try:
                return cache_file.read_text(encoding="utf-8")
            except OSError:
                pass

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
                    raw_bytes = resp.read(max_bytes)
                text = raw_bytes.decode("utf-8", errors="ignore")
                if cache_file is not None:
                    cache_file.write_text(text, encoding="utf-8")
                return text
            except urllib.error.HTTPError as exc:
                self._last_request_ts = time.monotonic()
                last_err = exc
                if exc.code in (403, 404):
                    raise
                time.sleep(0.5 * attempt)
            except (urllib.error.URLError, TimeoutError, ssl.SSLError) as exc:
                self._last_request_ts = time.monotonic()
                last_err = exc
                time.sleep(0.5 * attempt)

        raise RuntimeError(f"Failed to fetch SEC report from {url} after {max_retries} attempts: {last_err}")


def _clean_filing_html_to_text(html_or_text: str, max_chars: int = DEFAULT_MAX_SCRAPE_CHARS) -> str:
    """Convert raw SEC filing HTML/text into clean normalized lines capped at `max_chars`."""
    if not html_or_text:
        return ""
    parser = _HtmlTextExtractor()
    try:
        parser.feed(html_or_text)
        parser.close()
        text = parser.get_text()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", html_or_text)
        text = re.sub(r"\s+", " ", text).strip()

    filtered_lines = [
        line
        for line in text.splitlines()
        if len(line) >= 20 and "http://fasb.org/" not in line and "xmlns:" not in line
    ]
    joined = "\n".join(filtered_lines)
    return joined[:max_chars] if len(joined) > max_chars else joined


def _extract_report_findings(form: str, cleaned_text: str, max_highlights: int = 4) -> dict[str, Any]:
    """Extract 8-K item disclosures or 10-Q/10-K financial/MD&A highlights from scraped report text."""
    form_u = form.strip().upper()
    items_found: list[str] = []
    highlights: list[str] = []

    if not cleaned_text:
        return {"items": items_found, "highlights": highlights}

    if form_u == "8-K":
        seen_items: set[str] = set()
        for m in _ITEM_8K_PATTERN.finditer(cleaned_text):
            code = m.group(1).strip()
            label = re.sub(r"\s+", " ", (m.group(2) or "")).strip(" -–—.,")
            item_str = f"Item {code}" + (f" ({label[:55]})" if label else "")
            if item_str not in seen_items:
                seen_items.add(item_str)
                items_found.append(item_str)
            if len(items_found) >= 6:
                break

        for line in cleaned_text.splitlines():
            low = line.lower()
            if len(line) < 35 or len(line) > 280:
                continue
            if "forward-looking statements" in low or "safe harbor" in low:
                continue
            if any(kw in low for kw in _E8K_KEYWORDS) or _ITEM_8K_PATTERN.search(line):
                if line not in highlights:
                    highlights.append(line)
            if len(highlights) >= max_highlights:
                break

    elif form_u in ("10-Q", "10-K"):
        for line in cleaned_text.splitlines():
            low = line.lower()
            if len(line) < 40 or len(line) > 280:
                continue
            if "table of contents" in low or "forward-looking statements" in low:
                continue
            has_num = bool(re.search(r"(\$|\d+\.\d+|\b\d{1,3}(?:,\d{3})+\b|%)", line))
            if has_num and any(kw in low for kw in _Q10_KEYWORDS):
                if line not in highlights:
                    highlights.append(line)
            if len(highlights) >= max_highlights:
                break

    return {"items": items_found, "highlights": highlights}


def scrape_10q_8k_filings(
    filings: list[dict[str, Any]],
    client: SecReportScraperClient | None = None,
    max_scrapes_per_form: int = DEFAULT_MAX_SCRAPES_PER_FORM,
    max_scrape_chars: int = DEFAULT_MAX_SCRAPE_CHARS,
) -> list[dict[str, Any]]:
    """
    Scrape primary filing documents for recent `10-K`, `10-Q`, and `8-K` filings and attach
    `scraped_report` findings to each filing entry.
    """
    scraper = client or SecReportScraperClient()
    scraped_counts: dict[str, int] = {"10-K": 0, "10-Q": 0, "8-K": 0}
    enriched: list[dict[str, Any]] = []

    for filing in filings:
        if not isinstance(filing, dict):
            continue
        item = dict(filing)
        form = str(item.get("form") or "").strip().upper()
        doc_url = sanitize_url(item.get("document_url") or item.get("url"))
        acc = str(item.get("accession_number") or "").strip()
        acc_nodash = acc.replace("-", "") or f"filing_{len(enriched)}"

        if form not in ("10-K", "10-Q", "8-K"):
            item["scraped_report"] = {
                "scrape_status": "not_target_form",
                "items": [],
                "highlights": [],
                "excerpt": None,
            }
            enriched.append(item)
            continue

        if scraped_counts.get(form, 0) >= max_scrapes_per_form:
            item["scraped_report"] = {
                "scrape_status": "skipped_cap_reached",
                "items": [],
                "highlights": [],
                "excerpt": None,
            }
            enriched.append(item)
            continue

        if not doc_url:
            item["scraped_report"] = {
                "scrape_status": "missing_document_url",
                "items": [],
                "highlights": [],
                "excerpt": None,
            }
            enriched.append(item)
            continue

        scraped_counts[form] = scraped_counts.get(form, 0) + 1
        try:
            raw_doc = scraper.fetch_text(
                url=doc_url,
                cache_key=f"report_{form.lower()}_{acc_nodash}",
            )
            cleaned = _clean_filing_html_to_text(raw_doc, max_chars=max_scrape_chars)
            findings = _extract_report_findings(form=form, cleaned_text=cleaned)
            excerpt_lines = cleaned.splitlines()[:5]
            item["scraped_report"] = {
                "scrape_status": "ok",
                "items": findings["items"],
                "highlights": findings["highlights"],
                "excerpt": " ".join(excerpt_lines)[:400] if excerpt_lines else None,
            }
        except Exception as exc:
            item["scraped_report"] = {
                "scrape_status": f"error: {exc}",
                "items": [],
                "highlights": [],
                "excerpt": None,
            }

        enriched.append(item)

    return enriched


def summarize_10q_8k_from_scraped_filings(filings: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build a summary of `10-K`, `10-Q`, and `8-K` filings based on what scraping found in
    the filing reports, intended to be created before appending filings to a record.
    """
    filings_10k = [
        f for f in filings if isinstance(f, dict) and str(f.get("form") or "").strip().upper() == "10-K"
    ]
    filings_10q = [
        f for f in filings if isinstance(f, dict) and str(f.get("form") or "").strip().upper() == "10-Q"
    ]
    filings_8k = [
        f for f in filings if isinstance(f, dict) and str(f.get("form") or "").strip().upper() == "8-K"
    ]

    items_8k: list[str] = []
    highlights_8k: list[str] = []
    scraped_8k_cnt = 0
    latest_8k_date: str | None = None

    for f in filings_8k:
        if not latest_8k_date and f.get("filing_date"):
            latest_8k_date = str(f.get("filing_date"))
        sr = f.get("scraped_report") if isinstance(f.get("scraped_report"), dict) else {}
        if sr.get("scrape_status") == "ok":
            scraped_8k_cnt += 1
        for it in sr.get("items") or []:
            if it not in items_8k:
                items_8k.append(it)
        for hl in sr.get("highlights") or []:
            if hl not in highlights_8k:
                highlights_8k.append(hl)

    highlights_10q: list[str] = []
    scraped_10q_cnt = 0
    latest_10q_date: str | None = None
    latest_10q_period: str | None = None

    for f in filings_10q:
        if not latest_10q_date and f.get("filing_date"):
            latest_10q_date = str(f.get("filing_date"))
            latest_10q_period = str(f.get("report_date") or "") or None
        sr = f.get("scraped_report") if isinstance(f.get("scraped_report"), dict) else {}
        if sr.get("scrape_status") == "ok":
            scraped_10q_cnt += 1
        for hl in sr.get("highlights") or []:
            if hl not in highlights_10q:
                highlights_10q.append(hl)

    highlights_10k: list[str] = []
    scraped_10k_cnt = 0
    latest_10k_date: str | None = None
    for f in filings_10k:
        if not latest_10k_date and f.get("filing_date"):
            latest_10k_date = str(f.get("filing_date"))
        sr = f.get("scraped_report") if isinstance(f.get("scraped_report"), dict) else {}
        if sr.get("scrape_status") == "ok":
            scraped_10k_cnt += 1
        for hl in sr.get("highlights") or []:
            if hl not in highlights_10k:
                highlights_10k.append(hl)

    summary_parts: list[str] = []

    if filings_10q:
        q_lead = f"10-Q ({len(filings_10q)}, latest {latest_10q_date or '—'}"
        if latest_10q_period:
            q_lead += f", period {latest_10q_period}"
        q_lead += ")"
        if highlights_10q:
            summary_parts.append(f"{q_lead}: {highlights_10q[0]}")
        else:
            summary_parts.append(f"{q_lead}: no quarterly metric lines extracted")
    else:
        summary_parts.append("10-Q: none found")

    if filings_8k:
        k_lead = f"8-K ({len(filings_8k)}, latest {latest_8k_date or '—'}"
        if items_8k:
            k_lead += f", {', '.join(items_8k[:3])}"
        k_lead += ")"
        if highlights_8k:
            summary_parts.append(f"{k_lead}: {highlights_8k[0]}")
        else:
            summary_parts.append(f"{k_lead}: no event highlights extracted")
    else:
        summary_parts.append("8-K: none found")

    return {
        "count_10k": len(filings_10k),
        "count_10q": len(filings_10q),
        "count_8k": len(filings_8k),
        "scraped_10k_count": scraped_10k_cnt,
        "scraped_10q_count": scraped_10q_cnt,
        "scraped_8k_count": scraped_8k_cnt,
        "latest_10k_date": latest_10k_date,
        "latest_10q_date": latest_10q_date,
        "latest_10q_report_date": latest_10q_period,
        "latest_8k_date": latest_8k_date,
        "items_8k": items_8k[:6],
        "highlights_10k": highlights_10k[:4],
        "highlights_10q": highlights_10q[:4],
        "highlights_8k": highlights_8k[:4],
        "report_summary": " | ".join(summary_parts),
    }


def load_saved_sec_filings_for_symbol(
    symbol: str,
    sec_filings_path: Path | None = DEFAULT_SEC_FILINGS_PATH,
    scrape_if_missing: bool = True,
) -> dict[str, Any]:
    """
    Load 10-K / 10-Q / 8-K filings for `symbol` from `etf_ticker_sec_filings.json`,
    scraping unscraped documents if needed and building `summary_10q_8k`
    from the scraped findings before attaching filings.
    """
    sym = str(symbol or "").strip().upper()
    matched_entry: dict[str, Any] = {}

    if sec_filings_path is not None and sec_filings_path.exists():
        try:
            payload = json.loads(sec_filings_path.read_text(encoding="utf-8"))
            tickers = payload.get("tickers") if isinstance(payload, dict) else []
            if isinstance(tickers, list):
                for rec in tickers:
                    if isinstance(rec, dict) and str(rec.get("ticker") or "").strip().upper() == sym:
                        matched_entry = rec
                        break
        except Exception:
            matched_entry = {}

    raw_filings = (
        matched_entry.get("filings")
        if isinstance(matched_entry.get("filings"), list)
        else []
    )
    has_scraped = any(
        isinstance(f, dict) and isinstance(f.get("scraped_report"), dict)
        for f in raw_filings
    )
    if scrape_if_missing and raw_filings and not has_scraped:
        prepared_filings = scrape_10q_8k_filings(raw_filings)
    else:
        prepared_filings = [dict(f) for f in raw_filings if isinstance(f, dict)]

    summary_10q_8k = summarize_10q_8k_from_scraped_filings(prepared_filings)
    out: dict[str, Any] = {
        "ticker": sym,
        "cik_10": matched_entry.get("cik_10"),
        "sec_entity_name": matched_entry.get("sec_entity_name") or matched_entry.get("company"),
        "summary_10q_8k": summary_10q_8k,
    }
    out["filings"] = prepared_filings
    return out


def _normalize_source_top_label(source_raw: Any, fallback_has_news: bool = False) -> str:
    """Return top source label: '10K', '10Q', '8K', 'News', or 'None'."""
    s = str(source_raw or "").strip().upper()
    if "10-K" in s or s == "10K":
        return "10K"
    if "10-Q" in s or s == "10Q":
        return "10Q"
    if "8-K" in s or s == "8K":
        return "8K"
    if fallback_has_news or "NEWS" in s:
        return "News"
    return "None"


def _extract_matched_keywords(text: str, extra_tags: list[str] | None = None) -> list[str]:
    """Collect matched catalyst/macro/industry keywords plus any SEC Item codes."""
    low = text.lower()
    keywords: list[str] = []
    for tag in extra_tags or []:
        clean_tag = str(tag).strip()
        if clean_tag and clean_tag not in keywords:
            keywords.append(clean_tag)

    for terms in _CATALYST_PATTERNS.values():
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b", low) and term not in keywords:
                keywords.append(term)
                if len(keywords) >= 10:
                    return keywords
    return keywords


def _select_signal_bullets(
    paragraphs: list[str],
    fallback_highlights: list[str],
    max_bullets: int = 3,
) -> list[str]:
    """Pick sentences/paragraphs that contain catalyst keywords or concrete figures."""
    bullets: list[str] = []
    all_terms = tuple(t for terms in _CATALYST_PATTERNS.values() for t in terms)

    for para in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", para.strip())
        for sent in sentences:
            s = sent.strip()
            if len(s) < 40 or len(s) > 260:
                continue
            low = s.lower()
            has_catalyst = any(t in low for t in all_terms)
            has_metric = bool(re.search(r"(\$|\d+\.\d+|\b\d{1,3}(?:,\d{3})+\b|%)", s))
            if (has_catalyst or has_metric) and s not in bullets:
                bullets.append(s)
                if len(bullets) >= max_bullets:
                    return bullets

    for hl in fallback_highlights:
        clean_hl = str(hl).strip()
        if clean_hl and clean_hl not in bullets:
            bullets.append(clean_hl[:260])
            if len(bullets) >= max_bullets:
                break

    return bullets


def build_article_summary_columns(
    symbol: str,
    articles: list[dict[str, Any]],
    sec_filings: list[dict[str, Any]] | None = None,
    summary_10q_8k: dict[str, Any] | None = None,
    freshest_bucket: str = "none",
    scope_rollup: dict[str, Any] | None = None,
) -> dict[str, str]:
    """
    Build separate in-depth summary columns right after `Summary`:
      - `Article 1 Summary`
      - `Article 2 Summary`
      - `Article 3 Summary`
    Each column starts with the source label on top (`10K`, `10Q`, `8K`, `News`, or `None`),
    followed by an in-depth summary for that article slot.
    """
    sym = str(symbol or "SYMBOL").strip().upper()
    filings = sec_filings if isinstance(sec_filings, list) else []
    s_sum = summary_10q_8k if isinstance(summary_10q_8k, dict) else {}
    sc = scope_rollup if isinstance(scope_rollup, dict) else {}

    macro_txt = ", ".join(sc.get("macro") or []) or "—"
    ind_txt = ", ".join(sc.get("industry") or []) or "—"
    comp_txt = ", ".join(sc.get("company") or []) or sym

    # Collect filing details by form (10-K, 10-Q, 8-K)
    filing_by_form: dict[str, dict[str, Any]] = {}
    for f in filings:
        if not isinstance(f, dict):
            continue
        form_u = str(f.get("form") or "").strip().upper()
        if form_u in ("10-K", "10-Q", "8-K") and form_u not in filing_by_form:
            filing_by_form[form_u] = f

    signal_arts = [a for a in articles if isinstance(a, dict) and a.get("is_signal")]
    pool_arts = signal_arts if signal_arts else [a for a in articles if isinstance(a, dict)]

    # Determine top source labels for Article 1, Article 2, Article 3
    # Prefer available 10K/10Q/8K filing sources or News when filings are absent
    ordered_filing_forms = [fm for fm in ("10-K", "10-Q", "8-K") if fm in filing_by_form]
    if not ordered_filing_forms and s_sum.get("latest_8k_date"):
        ordered_filing_forms.append("8-K")
    if not ordered_filing_forms and s_sum.get("latest_10q_date"):
        ordered_filing_forms.append("10-Q")
    if not ordered_filing_forms and s_sum.get("latest_10k_date"):
        ordered_filing_forms.append("10-K")

    slot_sources: list[str] = []
    for idx in range(3):
        if idx < len(ordered_filing_forms):
            slot_sources.append(_normalize_source_top_label(ordered_filing_forms[idx], bool(pool_arts)))
        elif idx < len(pool_arts):
            slot_sources.append("News")
        elif ordered_filing_forms:
            slot_sources.append(_normalize_source_top_label(ordered_filing_forms[-1], bool(pool_arts)))
        elif pool_arts:
            slot_sources.append("News")
        else:
            slot_sources.append("None")

    col_names = ["Article 1 Summary", "Article 2 Summary", "Article 3 Summary"]
    out_cols: dict[str, str] = {}

    for idx, col_name in enumerate(col_names):
        top_src = slot_sources[idx]
        if top_src == "None":
            out_cols[col_name] = f"None\n{sym}: No scraped SEC filings or news articles available."
            continue

        # Build detailed text from matching filing or article for this slot
        form_key = "10-K" if top_src == "10K" else ("10-Q" if top_src == "10Q" else ("8-K" if top_src == "8K" else ""))
        f_obj = filing_by_form.get(form_key) if form_key else None
        art_obj = pool_arts[idx] if idx < len(pool_arts) else (pool_arts[0] if pool_arts else None)

        detail_bits: list[str] = []
        if f_obj:
            f_date = str(f_obj.get("filing_date") or "Recent").strip()
            desc = str(f_obj.get("description") or f"Form {form_key}").strip()
            sr = f_obj.get("scraped_report") if isinstance(f_obj.get("scraped_report"), dict) else {}
            items_list = sr.get("items") or []
            hls = sr.get("highlights") or []
            detail_bits.append(f"Filing {form_key} ({f_date}) — {desc}")
            if items_list:
                detail_bits.append(f"Items: {', '.join(items_list[:3])}")
            if hls:
                detail_bits.append(f"Key finding: {hls[0][:220]}")

        if art_obj:
            title = str(art_obj.get("title") or "Untitled").strip()
            pub = str(art_obj.get("publisher") or "Unknown").strip()
            pdate = str(art_obj.get("pub_date") or "Recent").strip()
            tilt = str(art_obj.get("tilt") or "neutral").strip()
            highlights = art_obj.get("article_highlights") or []
            lead = highlights[0][:200] if highlights else str(art_obj.get("summary") or "")[:200]
            detail_bits.append(f"News [{tilt}]: \"{title}\" ({pub}, {pdate})")
            if lead:
                detail_bits.append(f"Excerpt: {lead}")

        if not detail_bits:
            detail_bits.append(
                f"Freshest window: {freshest_bucket} | Company: {comp_txt} | Macro: {macro_txt} | Industry: {ind_txt}"
            )
        else:
            detail_bits.append(f"Scope: Company={comp_txt} | Macro={macro_txt} | Industry={ind_txt}")

        out_cols[col_name] = f"{top_src}\n" + " | ".join(detail_bits)

    return out_cols


def build_structured_report_items(
    symbol: str,
    sec_filings: list[dict[str, Any]],
    articles: list[dict[str, Any]],
    include_noise: bool = False,
) -> list[dict[str, Any]]:
    """
    Build an ordered list of numbered report entries with headline, signal,
    signal_bullets, keywords, and implications.
    """
    sym = str(symbol or "SYMBOL").strip().upper()
    items: list[dict[str, Any]] = []

    for filing in sec_filings:
        if not isinstance(filing, dict):
            continue
        form = str(filing.get("form") or "").strip().upper()
        if form not in ("10-K", "10-Q", "8-K"):
            continue
        sr = filing.get("scraped_report") if isinstance(filing.get("scraped_report"), dict) else {}
        if sr.get("scrape_status") != "ok":
            continue

        filing_date = str(filing.get("filing_date") or "Recent").strip()
        desc = str(filing.get("description") or f"Form {form} Filing").strip()
        doc_url = sanitize_url(filing.get("document_url") or filing.get("url"))
        sec_items = sr.get("items") or []
        highlights = sr.get("highlights") or []
        combined_text = " ".join(sec_items + highlights)

        signal_info = classify_signal_vs_noise(
            title=f"{sym} {form} {desc}",
            article_text=combined_text,
            symbol=sym,
            recency_bucket="recent_3d",
        )
        keywords = _extract_matched_keywords(combined_text, extra_tags=sec_items)
        bullets = _select_signal_bullets(highlights, highlights, max_bullets=3)

        idx = len(items) + 1
        items.append(
            {
                "index": idx,
                "label": f"Article {idx} ({sym} {form} Report)",
                "source_type": f"sec_{form.lower()}",
                "date": filing_date,
                "headline": f"{desc} ({filing_date})",
                "url": doc_url,
                "markdown_link": format_clickable_headline(f"{desc} ({filing_date})", doc_url),
                "signal": {
                    "classification": "signal",
                    "tilt": signal_info["tilt"],
                    "scope": signal_info["primary_scope"] or "company",
                    "catalysts": signal_info["catalysts"] or [f"sec_{form.lower()}"],
                },
                "signal_bullets": bullets or [sr.get("excerpt") or f"Filed Form {form} on {filing_date}."],
                "keywords": keywords,
                "implications": {
                    "company": signal_info["company_implication"],
                    "industry": signal_info["industry_implication"],
                },
            }
        )

    for art in articles:
        if not isinstance(art, dict):
            continue
        if not include_noise and not art.get("is_signal"):
            continue

        title = str(art.get("title") or "Untitled").strip()
        url = sanitize_url(art.get("url"))
        paragraphs = [p for p in (art.get("article_highlights") or []) if isinstance(p, str)]
        full_text = str(art.get("article_text") or art.get("summary") or "")
        body_paras = [p.strip() for p in full_text.split("\n\n") if p.strip()] or paragraphs

        bullets = _select_signal_bullets(body_paras, paragraphs, max_bullets=3)
        extra_tags = list(art.get("macro_signals") or []) + list(art.get("industry_signals") or [])
        keywords = _extract_matched_keywords(f"{title} {full_text}", extra_tags=extra_tags)

        idx = len(items) + 1
        items.append(
            {
                "index": idx,
                "label": f"Article {idx} ({sym} News — {art.get('publisher') or 'Unknown'})",
                "source_type": "news",
                "date": art.get("pub_date") or "Recent",
                "headline": title,
                "url": url,
                "markdown_link": format_clickable_headline(title, url),
                "signal": {
                    "classification": art.get("classification") or "signal",
                    "tilt": art.get("tilt") or "neutral",
                    "scope": art.get("primary_scope") or "company",
                    "catalysts": art.get("catalysts") or [],
                    "recency": art.get("recency_label") or "Unknown Age",
                },
                "signal_bullets": bullets or ([art["summary"]] if art.get("summary") else []),
                "keywords": keywords,
                "implications": {
                    "company": art.get("company_implication"),
                    "industry": art.get("industry_implication"),
                    "timing": art.get("timing_note"),
                },
            }
        )

    return items


def sanitize_url(raw_url: Any) -> str | None:
    """Return a valid HTTP/HTTPS URL string, or None if missing or malformed."""
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if cleaned.startswith(("https://", "http://")):
        return cleaned
    return None


def format_clickable_headline(title: str, url: Any) -> str:
    """Format a headline as a clickable Markdown link when a valid URL is available."""
    clean_title = str(title or "Untitled").strip() or "Untitled"
    valid_url = sanitize_url(url)
    if valid_url:
        return f"[{clean_title}]({valid_url})"
    return clean_title


def _collect_tickers_from_obj(obj: Any, out: list[str]) -> None:
    """Recursively extract ticker strings from common JSON structures."""
    if isinstance(obj, list):
        for item in obj:
            _collect_tickers_from_obj(item, out)
    elif isinstance(obj, dict):
        for key in ("ticker", "Ticker", "symbol", "Symbol"):
            val = obj.get(key)
            if isinstance(val, str):
                cleaned = val.strip().upper()
                if cleaned and len(cleaned) <= 12 and cleaned not in out:
                    out.append(cleaned)
        for nested_key in ("holdings", "rows", "data", "top10", "items", "etfs"):
            if nested_key in obj:
                _collect_tickers_from_obj(obj[nested_key], out)


def _collect_meta_from_obj(obj: Any, meta_map: dict[str, dict[str, str]]) -> None:
    """Extract optional company name and sector hints per ticker from etf_top10.json."""
    if isinstance(obj, list):
        for item in obj:
            _collect_meta_from_obj(item, meta_map)
    elif isinstance(obj, dict):
        tkr_val = None
        for k in ("ticker", "Ticker", "symbol", "Symbol"):
            if isinstance(obj.get(k), str) and obj.get(k).strip():
                tkr_val = obj.get(k).strip().upper()
                break
        if tkr_val:
            entry = meta_map.setdefault(tkr_val, {})
            for nk in ("company", "company_name", "name", "Name"):
                if isinstance(obj.get(nk), str) and obj.get(nk).strip() and "company" not in entry:
                    entry["company"] = obj.get(nk).strip()
            for sk in ("sector", "Sector", "industry", "Industry"):
                if isinstance(obj.get(sk), str) and obj.get(sk).strip() and "sector" not in entry:
                    entry["sector"] = obj.get(sk).strip()
        for nested_key in ("holdings", "rows", "data", "top10", "items", "etfs"):
            if nested_key in obj:
                _collect_meta_from_obj(obj[nested_key], meta_map)


def load_holding_metadata_from_top10_json(
    top10_path: Path | None = DEFAULT_TOP10_PATH,
) -> dict[str, dict[str, str]]:
    """Return {TICKER: {'company': ..., 'sector': ...}} if present in etf_top10.json."""
    meta_map: dict[str, dict[str, str]] = {}
    if top10_path is not None and top10_path.exists():
        try:
            payload = json.loads(top10_path.read_text(encoding="utf-8"))
            _collect_meta_from_obj(payload, meta_map)
        except Exception:
            pass
    return meta_map


def load_tickers_from_top10_json(
    top10_path: Path | None = DEFAULT_TOP10_PATH,
    extra_symbols: list[str] | None = None,
) -> list[str]:
    """Load unique tickers from etf_top10.json and optionally append benchmark ETFs."""
    tickers: list[str] = []

    if top10_path is not None and top10_path.exists():
        try:
            payload = json.loads(top10_path.read_text(encoding="utf-8"))
            _collect_tickers_from_obj(payload, tickers)
        except Exception:
            pass

    for sym in extra_symbols or []:
        cleaned = str(sym).strip().upper()
        if cleaned and cleaned not in tickers:
            tickers.append(cleaned)

    return tickers


def _parse_timestamp_utc(pub_raw: Any) -> tuple[datetime | None, str | None]:
    """Convert numeric epoch or ISO/UTC date strings into a timezone-aware UTC datetime."""
    if pub_raw is None or pub_raw == "":
        return None, None

    if isinstance(pub_raw, (int, float)) and pub_raw > 0:
        try:
            dt = datetime.fromtimestamp(float(pub_raw), tz=timezone.utc)
            return dt, dt.strftime("%Y-%m-%d %H:%M UTC")
        except Exception:
            return None, str(pub_raw)

    raw_str = str(pub_raw).strip()
    if not raw_str:
        return None, None

    for fmt in ("%Y-%m-%d %H:%M UTC", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(raw_str, fmt)
            dt = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
            return dt, dt.strftime("%Y-%m-%d %H:%M UTC")
        except ValueError:
            continue

    try:
        parsed = datetime.fromisoformat(raw_str.replace("Z", "+00:00"))
        dt = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
        return dt, dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return None, raw_str


def classify_recency(pub_date_str: str | None, now_dt: datetime | None = None) -> dict[str, Any]:
    """Classify article freshness into recency buckets with numeric decay weights."""
    now = now_dt or datetime.now(timezone.utc)
    dt, _ = _parse_timestamp_utc(pub_date_str)
    if dt is None:
        return {
            "age_hours": None,
            "recency_bucket": "unknown",
            "recency_label": "Unknown Age",
            "recency_weight": 0.4,
        }

    age_hours = round(max(0.0, (now - dt).total_seconds() / 3600.0), 1)
    if age_hours <= 24.0:
        return {
            "age_hours": age_hours,
            "recency_bucket": "breaking_24h",
            "recency_label": "Breaking (<=24h)",
            "recency_weight": 1.0,
        }
    if age_hours <= 72.0:
        return {
            "age_hours": age_hours,
            "recency_bucket": "recent_3d",
            "recency_label": "Recent (1–3d)",
            "recency_weight": 0.8,
        }
    if age_hours <= 168.0:
        return {
            "age_hours": age_hours,
            "recency_bucket": "this_week_7d",
            "recency_label": "This Week (3–7d)",
            "recency_weight": 0.55,
        }
    return {
        "age_hours": age_hours,
        "recency_bucket": "stale_older",
        "recency_label": "Stale (>7d)",
        "recency_weight": 0.25,
    }


def classify_signal_scope(
    title: str,
    summary: str = "",
    symbol: str = "",
    company_name: str = "",
    sector_hint: str = "",
) -> dict[str, Any]:
    """
    Classify which macro theme(s), industry/sector(s), and company/ticker a signal applies to.
    """
    combined = f"{title} {summary}".lower().strip()
    sym = str(symbol or "").strip().upper()
    comp = str(company_name or "").strip()

    macro_hits = [
        bucket
        for bucket, terms in MACRO_SIGNAL_BUCKETS.items()
        if any(term in combined for term in terms)
    ]

    industry_hits = [
        bucket
        for bucket, terms in INDUSTRY_SIGNAL_BUCKETS.items()
        if any(term in combined for term in terms)
    ]
    if not industry_hits and str(sector_hint or "").strip():
        industry_hits = [str(sector_hint).strip()]

    sym_mentioned = bool(sym and re.search(rf"\b{re.escape(sym)}\b", combined, re.IGNORECASE))
    comp_words = [
        w.lower()
        for w in re.findall(r"[A-Za-z]{3,}", comp)
        if w.lower() not in _COMPANY_STOPWORDS
    ]
    comp_mentioned = any(w in combined for w in comp_words)

    if sym_mentioned or comp_mentioned:
        company_target: str | None = comp or sym
    elif sym and not macro_hits and not industry_hits:
        company_target = comp or sym
    else:
        company_target = None

    if company_target:
        primary_scope = "company"
    elif industry_hits:
        primary_scope = "industry"
    elif macro_hits:
        primary_scope = "macro"
    else:
        primary_scope = "company" if sym else "macro"

    return {
        "primary_scope": primary_scope,
        "macro_signals": macro_hits,
        "industry_signals": industry_hits,
        "company_signal": company_target,
    }


def interpret_signal_implications(
    symbol: str,
    catalysts: list[str],
    tilt: str,
    recency_bucket: str,
    scope_info: dict[str, Any] | None = None,
) -> dict[str, str]:
    """
    Explain what a signal item implies for:
      1) the specific stock/company (or ETF if ETF ticker), and
      2) the broader industry/sector backdrop, paired with recency timing and scope.
    """
    sym = str(symbol or "SYMBOL").strip().upper()
    cats = set(catalysts or [])
    sc = scope_info if isinstance(scope_info, dict) else {}
    macro_list = sc.get("macro_signals") or []
    ind_list = sc.get("industry_signals") or []
    comp_target = sc.get("company_signal")

    direction_note = {
        "bullish": "constructive/upside tilt",
        "bearish": "cautious/downside tilt",
    }.get(str(tilt or "").lower(), "mixed/neutral tilt")

    if "earnings_guidance" in cats:
        company_imp = (
            f"Tests {comp_target or sym}'s reported results, margin durability, and forward guidance credibility "
            f"({direction_note})."
        )
        industry_imp = (
            f"Helps gauge whether {', '.join(ind_list) if ind_list else 'peers'} face shared demand/margin trends "
            "or company-specific execution."
        )
    elif "product_demand" in cats:
        company_imp = (
            f"Speaks to {comp_target or sym}'s product adoption, order/capex momentum, pricing power, or backlog "
            f"({direction_note})."
        )
        industry_imp = (
            f"Points to end-market demand strength, supply/capacity tightness, or competitive share shifts in "
            f"{', '.join(ind_list) if ind_list else 'the sector'}."
        )
    elif "ma_capital" in cats:
        company_imp = (
            f"Highlights capital allocation priorities—M&A, buybacks, dividends, or balance-sheet shifts—for "
            f"{comp_target or sym} ({direction_note})."
        )
        industry_imp = (
            f"Can signal consolidation, valuation benchmarks, or capital-return norms across "
            f"{', '.join(ind_list) if ind_list else 'the industry'}."
        )
    elif "macro_rates_credit" in cats or macro_list:
        macro_txt = ", ".join(macro_list) if macro_list else "macro/rate/credit"
        company_imp = (
            f"Connects [{macro_txt}] to {comp_target or sym}'s discount rate, borrowing/refinancing costs, or demand "
            f"({direction_note})."
        )
        industry_imp = (
            f"Reflects [{macro_txt}] transmission across {', '.join(ind_list) if ind_list else 'rate/credit-sensitive peers'}."
        )
    elif "analyst_regulatory" in cats:
        company_imp = (
            f"Captures analyst rating/target revisions or regulatory/legal/policy exposure affecting "
            f"{comp_target or sym} ({direction_note})."
        )
        industry_imp = (
            f"Flags regulatory rules, policy shifts, or sentiment changes that can spill over to "
            f"{', '.join(ind_list) if ind_list else 'sector peers'}."
        )
    else:
        company_imp = (
            f"Provides a direct catalyst update on {comp_target or sym} ({direction_note}) "
            "worth checking against price action."
        )
        industry_imp = (
            f"Adds context on {', '.join(ind_list) if ind_list else 'sector'} sentiment without yet proving "
            "a broad industry shift."
        )

    if recency_bucket == "breaking_24h":
        timing_note = "Breaking (<=24h): fresh catalyst—watch volume, gaps, and whether price confirms or fades."
    elif recency_bucket == "recent_3d":
        timing_note = "Recent (1–3d): active near-term story—check if price structure is holding or digesting the news."
    elif recency_bucket == "this_week_7d":
        timing_note = "This Week (3–7d): weekly context—less urgency than breaking news; let trend structure lead."
    elif recency_bucket == "stale_older":
        timing_note = "Stale (>7d): older headline—likely already priced in; treat as background rather than a new trigger."
    else:
        timing_note = "Age unknown: verify timestamp before treating as a fresh catalyst."

    return {
        "company_implication": company_imp,
        "industry_implication": industry_imp,
        "timing_note": timing_note,
    }


def classify_signal_vs_noise(
    title: str,
    summary: str = "",
    article_text: str = "",
    symbol: str = "",
    company_name: str = "",
    sector_hint: str = "",
    recency_bucket: str = "unknown",
) -> dict[str, Any]:
    """
    Separate material stock-moving news ('signal') from generic roundups/fluff ('noise'),
    evaluating full scraped article text when available (falling back to title + summary).
    """
    title_l = title.lower().strip()
    body_text = article_text.strip() if article_text and article_text.strip() else summary.strip()
    combined = f"{title_l} {body_text.lower()}".strip()
    tokens = {w.strip(".,!?:;()[]{}\"'$%") for w in combined.replace("/", " ").replace("-", " ").split()}

    catalysts_found: list[str] = []
    for cat_name, terms in _CATALYST_PATTERNS.items():
        if any(t in combined for t in terms):
            catalysts_found.append(cat_name)

    bull_hits = len(tokens & _BULL_WORDS)
    bear_hits = len(tokens & _BEAR_WORDS)
    if bull_hits > bear_hits:
        tilt = "bullish"
    elif bear_hits > bull_hits:
        tilt = "bearish"
    else:
        tilt = "neutral"

    noise_reasons: list[str] = []
    if any(p in title_l for p in _JUNK_PHRASES) or _JUNK_REGEX.search(title_l):
        noise_reasons.append("listicle/clickbait/roundup phrasing")

    sym_clean = symbol.strip().upper()
    sym_mentioned = bool(sym_clean and re.search(rf"\b{re.escape(sym_clean)}\b", combined, re.IGNORECASE))

    if not catalysts_found and (bull_hits + bear_hits) == 0 and not sym_mentioned:
        noise_reasons.append("no material catalyst or direct ticker match")

    signal_score = len(catalysts_found) * 2 + (bull_hits + bear_hits) + (1 if sym_mentioned else 0)
    if "listicle/clickbait/roundup phrasing" in noise_reasons:
        signal_score -= 3
    if recency_bucket == "stale_older":
        signal_score -= 1

    is_signal = signal_score >= 2 and "listicle/clickbait/roundup phrasing" not in noise_reasons
    classification = "signal" if is_signal else "noise"

    if is_signal:
        scope_info = classify_signal_scope(
            title=title,
            summary=body_text,
            symbol=sym_clean,
            company_name=company_name,
            sector_hint=sector_hint,
        )
        implications = interpret_signal_implications(
            symbol=sym_clean,
            catalysts=catalysts_found,
            tilt=tilt,
            recency_bucket=recency_bucket,
            scope_info=scope_info,
        )
    else:
        scope_info = {
            "primary_scope": None,
            "macro_signals": [],
            "industry_signals": [],
            "company_signal": None,
        }
        implications = {
            "company_implication": None,
            "industry_implication": None,
            "timing_note": None,
        }

    return {
        "classification": classification,
        "is_signal": is_signal,
        "signal_score": signal_score,
        "tilt": tilt,
        "catalysts": catalysts_found,
        "noise_reasons": noise_reasons,
        **scope_info,
        **implications,
    }


def normalize_news_article(
    raw: Any,
    source_symbol: str = "",
    company_name: str = "",
    sector_hint: str = "",
    now_dt: datetime | None = None,
    scrape_full_article: bool = True,
    article_scraper: NewsArticleScraperClient | None = None,
) -> dict[str, Any] | None:
    """
    Normalize raw yfinance news entries, optionally scrape the full article body from `url`,
    and attach recency, signal/noise, scope, and implication tags.
    """
    if not isinstance(raw, dict):
        return None

    content = raw.get("content") if isinstance(raw.get("content"), dict) else raw
    title = str(content.get("title") or raw.get("title") or "").strip()
    summary = str(
        content.get("summary")
        or content.get("description")
        or raw.get("summary")
        or ""
    ).strip()

    provider = content.get("provider") if isinstance(content.get("provider"), dict) else {}
    publisher = str(
        provider.get("displayName")
        or content.get("publisher")
        or raw.get("publisher")
        or ""
    ).strip()

    url_obj = (
        content.get("canonicalUrl")
        if isinstance(content.get("canonicalUrl"), dict)
        else (content.get("clickThroughUrl") if isinstance(content.get("clickThroughUrl"), dict) else {})
    )
    clean_url = sanitize_url(
        url_obj.get("url")
        or content.get("url")
        or raw.get("link")
        or ""
    )

    pub_raw = (
        content.get("pubDate")
        or content.get("displayTime")
        or raw.get("providerPublishTime")
        or ""
    )
    _, pub_date = _parse_timestamp_utc(pub_raw)

    if not title and not summary:
        return None

    if scrape_full_article and clean_url:
        scraper = article_scraper or NewsArticleScraperClient()
        scraped = scraper.scrape_url(clean_url)
    else:
        scraped = {
            "scrape_status": "skipped" if not scrape_full_article else "missing_url",
            "paragraphs": [],
            "full_text": "",
            "highlights": [],
        }

    scraped_text = str(scraped.get("full_text") or "").strip()
    scraped_highlights = scraped.get("highlights") if isinstance(scraped.get("highlights"), list) else []

    recency = classify_recency(pub_date, now_dt=now_dt)
    signal_info = classify_signal_vs_noise(
        title=title,
        summary=summary,
        article_text=scraped_text,
        symbol=source_symbol,
        company_name=company_name,
        sector_hint=sector_hint,
        recency_bucket=recency["recency_bucket"],
    )

    return {
        "symbol": source_symbol,
        "title": title,
        "markdown_link": format_clickable_headline(title, clean_url),
        "summary": summary,
        "article_scrape_status": scraped.get("scrape_status"),
        "article_text": scraped_text,
        "article_highlights": scraped_highlights,
        "publisher": publisher or "Unknown",
        "pub_date": pub_date,
        "url": clean_url,
        **recency,
        **signal_info,
    }


def fetch_symbol_news(
    symbol: str,
    count: int = 5,
    company_name: str = "",
    sector_hint: str = "",
    now_dt: datetime | None = None,
    scrape_full_articles: bool = True,
    article_scraper: NewsArticleScraperClient | None = None,
) -> list[dict[str, Any]]:
    """Fetch news for a single ticker via Ticker.get_news() with yf.Search() fallback and full-article scraping."""
    sym = str(symbol or "").strip().upper()
    if not sym or yf is None:
        return []

    scraper = article_scraper or (NewsArticleScraperClient() if scrape_full_articles else None)
    articles: list[dict[str, Any]] = []

    try:
        tk = yf.Ticker(sym)
        raw_items = tk.get_news(count=count, tab="news") if hasattr(tk, "get_news") else tk.news
        if isinstance(raw_items, list):
            for item in raw_items[:count]:
                parsed = normalize_news_article(
                    item,
                    source_symbol=sym,
                    company_name=company_name,
                    sector_hint=sector_hint,
                    now_dt=now_dt,
                    scrape_full_article=scrape_full_articles,
                    article_scraper=scraper,
                )
                if parsed:
                    articles.append(parsed)
    except Exception:
        articles = []

    if not articles and hasattr(yf, "Search"):
        try:
            search_res = yf.Search(sym, news_count=count)
            search_news = getattr(search_res, "news", None)
            if isinstance(search_news, list):
                for item in search_news[:count]:
                    parsed = normalize_news_article(
                        item,
                        source_symbol=sym,
                        company_name=company_name,
                        sector_hint=sector_hint,
                        now_dt=now_dt,
                        scrape_full_article=scrape_full_articles,
                        article_scraper=scraper,
                    )
                    if parsed:
                        articles.append(parsed)
        except Exception:
            pass

    seen_titles: set[str] = set()
    unique_articles: list[dict[str, Any]] = []
    for art in articles:
        key = art["title"].lower()
        if key not in seen_titles:
            seen_titles.add(key)
            unique_articles.append(art)

    return unique_articles[:count]


def build_symbol_news_report(
    symbol: str,
    articles: list[dict[str, Any]],
    sec_filings: list[dict[str, Any]] | None = None,
    sec_filings_path: Path | None = DEFAULT_SEC_FILINGS_PATH,
    scrape_sec_reports: bool = True,
    include_noise_in_articles: bool = False,
) -> dict[str, Any]:
    """
    Keep `summary` unchanged while attaching separate `Article 1 Summary`,
    `Article 2 Summary`, and `Article 3 Summary` columns (each with top source
    label `10K` / `10Q` / `8K` / `News` / `None`) and numbered `articles`.
    """
    signal_items = [a for a in articles if a.get("is_signal")]
    noise_items = [a for a in articles if not a.get("is_signal")]
    scraped_ok_count = sum(1 for a in articles if a.get("article_scrape_status") == "ok")

    bucket_counts: dict[str, int] = {}
    for a in articles:
        b = str(a.get("recency_bucket") or "unknown")
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    freshest_bucket = "none"
    for candidate_b in ("breaking_24h", "recent_3d", "this_week_7d", "stale_older", "unknown"):
        if bucket_counts.get(candidate_b, 0) > 0:
            freshest_bucket = candidate_b
            break

    rolled_macro: list[str] = []
    rolled_industry: list[str] = []
    rolled_company: list[str] = []
    for s in signal_items:
        for m in s.get("macro_signals") or []:
            if m not in rolled_macro:
                rolled_macro.append(m)
        for ind in s.get("industry_signals") or []:
            if ind not in rolled_industry:
                rolled_industry.append(ind)
        comp = s.get("company_signal")
        if comp and comp not in rolled_company:
            rolled_company.append(comp)

    top_signal = signal_items[0] if signal_items else None
    implications_overview = {
        "macro": rolled_macro,
        "industry": rolled_industry,
        "company": rolled_company,
        "company_takeaway": top_signal["company_implication"] if top_signal else None,
        "industry_takeaway": top_signal["industry_implication"] if top_signal else None,
        "timing_note": top_signal["timing_note"] if top_signal else None,
    }

    if sec_filings is not None:
        prepared_sec = (
            scrape_10q_8k_filings(sec_filings)
            if (scrape_sec_reports and sec_filings)
            else [dict(f) for f in sec_filings if isinstance(f, dict)]
        )
        summary_10q_8k = summarize_10q_8k_from_scraped_filings(prepared_sec)
        sec_bundle = {
            "ticker": str(symbol or "").strip().upper(),
            "summary_10q_8k": summary_10q_8k,
            "filings": prepared_sec,
        }
    else:
        sec_bundle = load_saved_sec_filings_for_symbol(
            symbol=symbol,
            sec_filings_path=sec_filings_path,
            scrape_if_missing=scrape_sec_reports,
        )
        summary_10q_8k = sec_bundle.get("summary_10q_8k") or summarize_10q_8k_from_scraped_filings([])

    sec_filings_list = sec_bundle.get("filings") or []
    numbered_articles = build_structured_report_items(
        symbol=symbol,
        sec_filings=sec_filings_list,
        articles=articles,
        include_noise=include_noise_in_articles,
    )

    summary_text = (
        f"{symbol}: {len(numbered_articles)} listed entries ({len(signal_items)} signal / "
        f"{len(noise_items)} noise out of {len(articles)} news items, "
        f"scraped full articles: {scraped_ok_count}/{len(articles)}, freshest: {freshest_bucket})"
    )

    article_cols = build_article_summary_columns(
        symbol=symbol,
        articles=articles,
        sec_filings=sec_filings_list,
        summary_10q_8k=summary_10q_8k,
        freshest_bucket=freshest_bucket,
        scope_rollup={
            "macro": rolled_macro,
            "industry": rolled_industry,
            "company": rolled_company,
        },
    )

    return {
        "symbol": symbol,
        "total_count": len(articles),
        "scraped_articles_count": scraped_ok_count,
        "signal_count": len(signal_items),
        "noise_count": len(noise_items),
        "freshest_recency_bucket": freshest_bucket,
        "recency_counts": bucket_counts,
        "scope_rollup": {
            "macro": rolled_macro,
            "industry": rolled_industry,
            "company": rolled_company,
        },
        "articles": numbered_articles,
        "signal_articles": signal_items,
        "noise_articles": noise_items,
        "implications_overview": implications_overview,
        "summary_10q_8k": summary_10q_8k,
        "sec_10q_8k_filings": sec_filings_list,
        "summary": summary_text,
        **article_cols,
    }


def fetch_top10_news(
    top10_path: Path | None = DEFAULT_TOP10_PATH,
    extra_symbols: list[str] | None = None,
    count_per_symbol: int = 3,
    now_dt: datetime | None = None,
    scrape_full_articles: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Load tickers and optional company/sector metadata from etf_top10.json and fetch/scrape news."""
    symbols = load_tickers_from_top10_json(top10_path=top10_path, extra_symbols=extra_symbols)
    meta_map = load_holding_metadata_from_top10_json(top10_path=top10_path)
    scraper = NewsArticleScraperClient() if scrape_full_articles else None
    return {
        sym: fetch_symbol_news(
            sym,
            count=count_per_symbol,
            company_name=meta_map.get(sym, {}).get("company", ""),
            sector_hint=meta_map.get(sym, {}).get("sector", ""),
            now_dt=now_dt,
            scrape_full_articles=scrape_full_articles,
            article_scraper=scraper,
        )
        for sym in symbols
    }


def render_streamlit_news_report(
    report: dict[str, Any],
    show_noise: bool = False,
    use_dataframe: bool = False,
) -> None:
    """
    Optional Streamlit helper to render `Summary` alongside separate
    `Article 1 Summary`, `Article 2 Summary`, and `Article 3 Summary` columns.
    """
    import pandas as pd
    import streamlit as st

    sym = report.get("symbol", "SYMBOL")
    st.markdown(f"**{report.get('summary', sym)}**")

    if use_dataframe:
        df = pd.DataFrame(
            [
                {
                    "Symbol": sym,
                    "Summary": report.get("summary") or sym,
                    "Article 1 Summary": report.get("Article 1 Summary") or "",
                    "Article 2 Summary": report.get("Article 2 Summary") or "",
                    "Article 3 Summary": report.get("Article 3 Summary") or "",
                }
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Article 1 Summary**")
            st.markdown(report.get("Article 1 Summary") or "None")
        with c2:
            st.markdown("**Article 2 Summary**")
            st.markdown(report.get("Article 2 Summary") or "None")
        with c3:
            st.markdown("**Article 3 Summary**")
            st.markdown(report.get("Article 3 Summary") or "None")

    if show_noise:
        noise_items = report.get("noise_articles") or []
        if noise_items:
            with st.expander(f"Filtered Noise ({len(noise_items)})"):
                for n in noise_items:
                    link_md = n.get("markdown_link") or format_clickable_headline(n.get("title", ""), n.get("url"))
                    reasons = ", ".join(n.get("noise_reasons") or [])
                    st.markdown(f"- {link_md} — *{n.get('publisher', 'Unknown')}* ({reasons})")


if __name__ == "__main__":
    loaded = load_tickers_from_top10_json(extra_symbols=["SPY"])
    print(f"Loaded {len(loaded)} tickers:", loaded)
    news_map = fetch_top10_news(extra_symbols=["SPY"], count_per_symbol=3, scrape_full_articles=True)
    for sym, arts in news_map.items():
        report = build_symbol_news_report(sym, arts)
        print(f"\n=== {report['summary']} ===")
        print(f"  Article 1 Summary : {report.get('Article 1 Summary')}")
        print(f"  Article 2 Summary : {report.get('Article 2 Summary')}")
        print(f"  Article 3 Summary : {report.get('Article 3 Summary')}")
