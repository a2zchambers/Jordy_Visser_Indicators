from __future__ import annotations

from datetime import datetime, timezone
from html import unescape
import json
from pathlib import Path
import random
import re
import time
from typing import Any
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]

DEFAULT_JSON_PATH = Path("yahoo_topic_news_store.json")
DEFAULT_ENRICHED_JSON_PATH = Path("parsed_articles_enriched.json")
DEFAULT_ENRICHED_CSV_PATH = Path("parsed_articles_enriched.csv")

TOPIC_BUCKETS: dict[str, tuple[str, ...]] = {
    "us_currency_fx": (
        "dollar",
        "u.s. dollar",
        "us dollar",
        "dxy",
        "greenback",
        "currency",
        "currencies",
        "fx",
        "forex",
        "yen",
        "yuan",
        "renminbi",
        "euro",
        "pound",
        "sterling",
        "exchange rate",
    ),
    "fed_rates_bonds": (
        "fed",
        "federal reserve",
        "fomc",
        "powell",
        "warsh",
        "fed funds",
        "rate cut",
        "rate cuts",
        "rate hike",
        "rate hikes",
        "interest rate",
        "interest rates",
        "treasury",
        "treasuries",
        "bond",
        "bonds",
        "bond market",
        "yield",
        "yields",
        "10-year",
        "2-year",
        "30-year",
        "10y",
        "2y",
        "2s10s",
        "yield curve",
        "mortgage rate",
        "mortgage rates",
        "central bank",
        "ecb",
        "boj",
        "pboc",
    ),
    "high_yield_credit": (
        "high yield",
        "high-yield",
        "junk bond",
        "junk bonds",
        "credit spread",
        "credit spreads",
        "corporate bond",
        "corporate bonds",
        "leveraged loan",
        "leveraged loans",
        "baa",
        "investment grade",
        "liquidity",
        "default",
        "defaults",
        "delinquency",
        "delinquencies",
        "charge-off",
        "charge-offs",
        "refinancing",
        "cmbs",
        "money market",
    ),
    "oil_mines_commodities_copper": (
        "oil",
        "crude oil",
        "wti",
        "brent",
        "mine",
        "mines",
        "mining",
        "miner",
        "miners",
        "commodity",
        "commodities",
        "copper",
        "gold",
        "silver",
        "lithium",
        "uranium",
        "nickel",
        "zinc",
        "aluminum",
        "steel",
        "iron ore",
        "natural gas",
        "lng",
        "refinery",
        "refineries",
        "pipeline",
        "pipelines",
        "cper",
        "uso",
        "ung",
        "gld",
        "xlb",
        "xle",
    ),
    "weather_power_storms_shortages": (
        "weather",
        "severe weather",
        "extreme weather",
        "power outage",
        "power outages",
        "blackout",
        "blackouts",
        "grid outage",
        "storm",
        "storms",
        "winter storm",
        "hurricane",
        "hurricanes",
        "tornado",
        "tornadoes",
        "flood",
        "floods",
        "flooding",
        "drought",
        "heatwave",
        "wildfire",
        "wildfires",
        "freeze",
        "deep freeze",
        "food shortage",
        "food shortages",
        "shortage",
        "shortages",
        "supply shortage",
        "crop failure",
        "grain",
        "wheat",
        "corn",
        "soybeans",
        "fertilizer",
        "water shortage",
        "famine",
        "rationing",
        "outage",
        "outages",
        "strike",
        "strikes",
        "walkout",
    ),
    "logistics_shipping_transport": (
        "logistics",
        "shipping",
        "shipper",
        "shippers",
        "transport",
        "transportation",
        "maritime",
        "vessel",
        "vessels",
        "tanker",
        "tankers",
        "container",
        "containers",
        "freight",
        "air freight",
        "ocean freight",
        "trucking",
        "truckload",
        "rail",
        "railroad",
        "port",
        "ports",
        "port congestion",
        "canal",
        "suez",
        "panama canal",
        "chokepoint",
        "warehouse",
        "warehousing",
        "distribution",
        "supply chain",
        "supply chains",
        "customs",
        "demurrage",
        "baltic dry",
    ),
    "cyber_infrastructure_outages": (
        "cyberattack",
        "cyber attack",
        "ransomware",
        "data breach",
        "cyber",
        "system outage",
        "payment outage",
        "clearing outage",
        "cloud outage",
        "infrastructure outage",
        "grid attack",
    ),
    "health_bio_outbreaks": (
        "outbreak",
        "outbreaks",
        "pandemic",
        "epidemic",
        "quarantine",
        "quarantines",
        "bird flu",
        "avian flu",
        "h5n1",
        "foot-and-mouth",
        "livestock disease",
        "blight",
        "public health emergency",
        "who emergency",
        "cdc",
    ),
    "sovereign_banking_liquidity_stress": (
        "sovereign debt",
        "credit downgrade",
        "downgraded",
        "bank run",
        "bank failure",
        "bank crisis",
        "bailout",
        "rescue",
        "emergency lending",
        "discount window",
        "repo",
        "funding stress",
        "liquidity crunch",
        "private credit",
        "solvency",
        "run on",
    ),
    "international_national_trade": (
        "tariff",
        "tariffs",
        "trade war",
        "trade deal",
        "trade policy",
        "international trade",
        "national trade",
        "export control",
        "export controls",
        "exports",
        "imports",
        "import duty",
        "import duties",
        "customs",
        "sanction",
        "sanctions",
        "embargo",
        "bilateral trade",
        "wto",
        "reshoring",
        "nearshoring",
    ),
    "immigration_people_actions": (
        "immigration",
        "immigrant",
        "immigrants",
        "migrant",
        "migrants",
        "visa",
        "visas",
        "workforce",
        "workers",
        "labor force",
        "population",
        "migration",
    ),
    "politics_policy_taxes": (
        "politics",
        "political",
        "white house",
        "congress",
        "senate",
        "house",
        "legislation",
        "bill",
        "law",
        "ruling",
        "rule",
        "election",
        "administration",
        "policy",
        "regulator",
        "regulatory",
        "antitrust",
        "executive order",
        "tax",
        "taxes",
        "taxation",
        "tax policy",
        "corporate tax",
        "capital gains",
        "fiscal",
        "debt ceiling",
        "budget",
        "spending bill",
    ),
    "economic_pci_construction_shipments": (
        "economy",
        "economic",
        "gdp",
        "recession",
        "economic growth",
        "pci",
        "personal consumption",
        "per capita income",
        "construction",
        "building permits",
        "housing starts",
        "home sales",
        "shipments",
        "shipment",
        "cargo",
        "pmi",
        "ism",
        "consumer confidence",
        "consumer sentiment",
        "retail sales",
        "manufacturing",
        "industrial production",
    ),
    "world_geopolitics": (
        "geopolitical",
        "geopolitics",
        "foreign policy",
        "diplomatic",
        "diplomacy",
        "conflict",
        "war",
        "border",
        "overseas",
        "china",
        "beijing",
        "europe",
        "eurozone",
        "middle east",
        "asia",
        "taiwan",
        "ukraine",
        "russia",
        "opec",
        "opec+",
    ),
    "inflation_prices": (
        "inflation",
        "cpi",
        "pce",
        "ppi",
        "pricing power",
        "wage",
        "wages",
        "disinflation",
        "deflation",
        "cost of living",
        "food prices",
        "energy prices",
    ),
    "labor_housing_indirect": (
        "jobless",
        "claims",
        "initial claims",
        "payrolls",
        "nonfarm",
        "unemployment",
        "labor market",
        "hiring",
        "layoffs",
        "jolts",
        "housing",
        "inventory",
        "inventories",
        "rent",
        "rents",
    ),
}

INDUSTRY_SIGNAL_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "Semiconductors & AI Hardware": (
        "Semiconductors, chipmakers, wafer/foundry supply & AI data center capex",
        ("semiconductor", "chip", "chips", "chipmaker", "chipmakers", "hbm", "dram", "nand", "foundry", "wafer", "ai", "data center", "gpu"),
    ),
    "Oil, Gas & Energy": (
        "Crude oil/WTI/Brent, LNG, refining margins, pipelines & energy producers",
        ("oil", "crude", "wti", "brent", "refining", "lng", "natural gas", "pipeline", "opec", "energy"),
    ),
    "Mines, Metals & Copper": (
        "Mining operations, copper/gold/silver/lithium/steel prices & raw materials",
        ("mine", "mines", "mining", "miner", "copper", "gold", "silver", "lithium", "uranium", "nickel", "steel", "aluminum", "commodity", "commodities"),
    ),
    "Utilities, Power & Grid": (
        "Electric power grid, power outages/blackouts, utility load & regulated rates",
        ("utility", "utilities", "power outage", "blackout", "grid", "electric power", "megawatt"),
    ),
    "Logistics, Shipping & Freight": (
        "Ocean/air freight, shipping lanes, port/canal chokepoints, trucking & rail",
        ("logistics", "shipping", "shipper", "maritime", "vessel", "tanker", "container", "freight", "trucking", "rail", "port", "canal", "supply chain"),
    ),
    "Financials, Banks & Credit": (
        "Banks, lending/credit spreads, bond yields, refinancing & liquidity conditions",
        ("bank", "banks", "banking", "credit", "spread", "spreads", "bond", "bonds", "yield", "yields", "loan", "loans", "default", "liquidity"),
    ),
    "Housing, Construction & Real Estate": (
        "Homebuilders, construction activity, housing starts/permits, mortgages & REITs",
        ("construction", "housing", "mortgage", "homebuilder", "homebuilders", "reit", "real estate", "rent", "rents"),
    ),
    "Consumer, Retail & Food Supply": (
        "Consumer spending, retail/auto demand, food/agriculture supply & grocery prices",
        ("retail", "consumer", "auto", "autos", "food", "crop", "grain", "wheat", "corn", "soybeans", "agriculture", "grocery"),
    ),
    "Health Care & Bio": (
        "Biotech/pharma, clinical/regulatory approvals, public health & outbreaks",
        ("biotech", "pharma", "drug", "fda", "clinical", "health care", "healthcare", "outbreak", "pandemic", "quarantine"),
    ),
}

MARKET_ECONOMY_AFFECTED_MAP: dict[str, str] = {
    "us_currency_fx": "FX Market & Trade: US Dollar (DXY), currency pairs, import/export competitiveness & global dollar liquidity",
    "fed_rates_bonds": "Rates & Bond Market: Fed funds path, Treasury curve (2Y/10Y/30Y), borrowing costs & mortgage rates",
    "high_yield_credit": "Credit & Financing Market: High-yield/IG spreads, leveraged loans, corporate refinancing & default risk",
    "oil_mines_commodities_copper": "Commodities & Input Costs: Energy, copper/metals, mining supply & industrial raw material margins",
    "weather_power_storms_shortages": "Physical Infrastructure & Supply: Severe weather/storms, power grid reliability, food/water/material shortages & strikes",
    "logistics_shipping_transport": "Global Trade & Distribution: Maritime/air/rail/trucking freight rates, port/canal bottlenecks & delivery lead times",
    "cyber_infrastructure_outages": "Digital & Financial Plumbing: Cloud/payment/clearing uptime, cyber risk & enterprise operational continuity",
    "health_bio_outbreaks": "Labor & Bio-Supply Continuity: Workforce availability, travel/logistics & livestock/crop/public health stability",
    "sovereign_banking_liquidity_stress": "Systemic Stability & Funding: Sovereign credit, bank balance sheets, repo/funding markets & financial contagion risk",
    "international_national_trade": "Cross-Border Commerce: Tariffs, sanctions, export controls, supply-chain routing & imported inflation",
    "immigration_people_actions": "Labor & Demographics: Workforce supply, wage dynamics, population flows & leadership/governance shifts",
    "politics_policy_taxes": "Fiscal & Regulatory Environment: Tax policy, government spending/debt, legislation & industry regulation",
    "economic_pci_construction_shipments": "Real Economy Activity: GDP growth, consumer spending/PCI, construction, manufacturing & freight shipments",
    "world_geopolitics": "Global Risk & Supply Routes: Geopolitical tensions, conflicts, alliances & energy/trade route risk premia",
    "inflation_prices": "Price Level & Purchasing Power: CPI/PCE/PPI inflation, real wages & central bank tightening/easing pressure",
    "labor_housing_indirect": "Jobs & Household Balance Sheets: Payrolls/jobless claims, hiring/layoffs, home prices/rents & inventories",
}

TRANSMISSION_CHAIN_MAP: dict[str, str] = {
    "fed_rates_bonds": "Fed policy / Treasury yield shift -> higher/lower borrowing & discount rates -> equity valuation & credit refinancing pressure",
    "us_currency_fx": "US Dollar (DXY) move -> import/export price shift & foreign-revenue translation -> multinational earnings & EM liquidity impact",
    "high_yield_credit": "Credit spread widening/tightening -> corporate debt refinancing cost -> lower-rated borrower default & capex risk",
    "oil_mines_commodities_copper": "Commodity/energy/metals price shift -> producer revenue vs. downstream input costs -> industrial & transport margin compression",
    "weather_power_storms_shortages": "Physical disruption / outage / shortage -> sudden supply bottleneck -> spot price spike & localized output loss",
    "logistics_shipping_transport": "Freight/port/canal bottleneck -> higher shipping rates & longer delivery lead times -> inventory delays & retail/industrial cost pass-through",
    "cyber_infrastructure_outages": "Cyber/system outage -> payment/cloud/grid downtime -> immediate operational halt & remediation expense",
    "health_bio_outbreaks": "Health/bio outbreak or quarantine -> labor/travel/crop disruption -> supply contraction & healthcare/staples demand shift",
    "sovereign_banking_liquidity_stress": "Bank/sovereign funding stress -> tighter interbank/repo liquidity -> broader credit contraction & risk-off repricing",
    "international_national_trade": "Tariffs / sanctions / export controls -> higher cross-border input costs & supply-chain rerouting -> margin pressure & imported inflation",
    "immigration_people_actions": "Workforce/migration/leadership shift -> labor availability & wage pressure -> sector capacity & corporate strategy adjustment",
    "politics_policy_taxes": "Tax / legislative / regulatory change -> after-tax cash flow & compliance shift -> sector capital allocation repricing",
    "economic_pci_construction_shipments": "Macro demand / construction / shipment shift -> revenue & volume growth -> cyclical earnings & Fed policy expectations",
    "world_geopolitics": "Geopolitical conflict / OPEC+ / diplomatic shift -> energy & trade route risk premium -> commodity volatility & global risk-off flows",
    "inflation_prices": "CPI/PCE/wage inflation surprise -> real purchasing power & Fed rate path repricing -> bond yield & equity multiple adjustment",
    "labor_housing_indirect": "Payrolls / jobless claims / housing inventory shift -> household income & shelter costs -> consumer spending & rate-sensitive sectors",
}

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "will", "have", "has",
    "had", "are", "was", "were", "been", "being", "into", "over", "under", "after",
    "before", "about", "amid", "as", "at", "by", "in", "of", "on", "or", "to",
    "a", "an", "is", "it", "its", "their", "they", "them", "he", "she", "we",
    "you", "your", "our", "but", "not", "no", "so", "if", "than", "then", "more",
    "most", "some", "such", "only", "very", "also", "just", "now", "new", "says",
    "said", "could", "would", "should", "may", "might", "can", "all", "any",
}

_IMMEDIATE_SHORT_TERM_TERMS = (
    "today", "intraday", "rises", "falls", "jumps", "plunges", "surges", "drops",
    "bps", "yield rises", "yield falls", "holds rates", "rate decision", "fomc",
    "breaking", "earnings", "beat", "miss", "outage", "blackout", "strike", "storm",
    "flash", "spike", "sell-off", "rally",
)
_STRUCTURAL_MULTI_MONTH_TERMS = (
    "tariff", "tariffs", "trade war", "trade policy", "legislation", "bill", "law",
    "tax policy", "corporate tax", "reshoring", "nearshoring", "supply chain",
    "supply chains", "infrastructure", "construction", "housing starts", "building permits",
    "immigration", "demographics", "sanctions", "export controls", "capacity", "capex",
    "multi-year", "long-term", "structural", "debt ceiling", "fiscal",
)

_FACT_CONCRETE_VERBS = (
    "holds", "held", "cut", "cuts", "raised", "raises", "hiked", "rises", "rose",
    "fell", "falls", "dropped", "jumped", "surged", "plunged", "reported", "released",
    "published", "announced", "signed", "enacted", "passed", "imposed", "issued",
    "filed", "disclosed", "acquired", "bought", "sold", "struck", "halted", "closed",
    "signaled", "stated", "said", "testified",
)
_SPIN_SPECULATION_PHRASES = (
    "could ", "might ", "may ", "would ", "if ", "what if", "predict", "prediction",
    "forecast", "projected", "rumor", "reportedly", "sources say", "people familiar",
    "analyst says", "analysts say", "wall street expects", "stocks to buy",
    "stocks to watch", "here's why", "should you buy", "should you sell", "opinion:",
    "commentary:", "editorial:",
)
_DIRECT_QUOTE_RE = re.compile(r'["“]([^"”]{6,180})["”]')

_BULLISH_WORDS = {
    "surge", "surges", "soar", "soars", "rally", "rallies", "rebound", "gain", "gains",
    "rise", "rises", "rose", "expand", "expands", "growth", "beat", "beats", "strong",
    "cut", "cuts", "easing", "record high", "recovery",
}
_BEARISH_WORDS = {
    "plunge", "plunges", "drop", "drops", "dropped", "fall", "falls", "fell", "slump",
    "recession", "contraction", "spike", "spikes", "tariff", "tariffs", "sanction",
    "sanctions", "shortage", "shortages", "outage", "outages", "blackout", "downgrade",
    "default", "layoffs", "warning", "warns", "risk", "risks", "crisis", "hike", "hikes",
}
_ENTITY_PATTERN = re.compile(
    r"\b(?:Federal Reserve|Fed|FOMC|Treasury|White House|Congress|Senate|House|"
    r"SEC|FTC|DOJ|ECB|BOJ|PBOC|OPEC\+?|EIA|USDA|BLS|Commerce Department|"
    r"Jerome Powell|Kevin Warsh|Scott Bessent|Donald Trump|China|Europe|Eurozone|"
    r"Nvidia|Apple|Microsoft|Broadcom|Valero|Exxon|Chevron|JPMorgan)\b"
)
_METRIC_PATTERN = re.compile(
    r"(?:\$\s?\d+(?:\.\d+)?\s?(?:billion|million|trillion|b|m|t)?|\d+(?:\.\d+)?\s?(?:%|bps|percent))",
    re.IGNORECASE,
)

ENRICHED_COLUMNS: list[str] = [
    "Primary Topic",
    "Search Term",
    "Headline",
    "Summary",
    "Fact vs. Spin",
    "Fact Basis",
    "Time Horizon",
    "Transmission Mechanism",
    "Macro Signals",
    "Industry / Sector Signals",
    "Affects Market / Economy",
    "Keywords",
    "Directional Tilt",
    "Key Metrics",
    "Key Entities",
    "Signal Strength (0-10)",
    "Confidence / Source Quality",
    "Summary Source",
    "Published",
    "URL",
]


def utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def sanitize_url(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    return cleaned if cleaned.startswith(("https://", "http://")) else None


def build_yahoo_search_url(query: str) -> str:
    return f"https://finance.yahoo.com/lookup/?s={urllib.parse.quote(str(query or '').strip())}"


def normalize_headline_key(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (title or "").lower())
    words = [w for w in cleaned.split() if len(w) > 2]
    return " ".join(words[:10])


def parse_utc_timestamp(pub_raw: Any) -> tuple[datetime | None, str | None]:
    if pub_raw is None or pub_raw == "":
        return None, None
    if isinstance(pub_raw, (int, float)) and pub_raw > 0:
        try:
            dt = datetime.fromtimestamp(float(pub_raw), tz=timezone.utc)
            return dt, dt.strftime("%Y-%m-%d %H:%M UTC")
        except Exception:
            return None, str(pub_raw)
    s = str(pub_raw).strip()
    if not s:
        return None, None
    for fmt in (
        "%Y-%m-%d %H:%M UTC",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d",
    ):
        try:
            parsed = datetime.strptime(s, fmt)
            dt = (
                parsed.replace(tzinfo=timezone.utc)
                if parsed.tzinfo is None
                else parsed.astimezone(timezone.utc)
            )
            return dt, dt.strftime("%Y-%m-%d %H:%M UTC")
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
        dt = (
            parsed.replace(tzinfo=timezone.utc)
            if parsed.tzinfo is None
            else parsed.astimezone(timezone.utc)
        )
        return dt, dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return None, s


def check_article_recency(
    pub_date_str: str | None,
    now_dt: datetime | None = None,
    max_age_days: float = 14.0,
    today_only: bool = False,
    timezone_name: str = "America/New_York",
) -> tuple[bool, float | None]:
    """Check whether an article falls within today's local date or max_age_days."""
    now_utc = now_dt or datetime.now(timezone.utc)
    dt_utc, _ = parse_utc_timestamp(pub_date_str)
    if dt_utc is None:
        return (not today_only), None
    age_days = round(max(0.0, (now_utc - dt_utc).total_seconds() / 86400.0), 4)
    if today_only:
        tz = ZoneInfo(timezone_name)
        now_local = now_utc.astimezone(tz)
        dt_local = dt_utc.astimezone(tz)
        in_window = (dt_local.date() == now_local.date()) and (
            dt_utc <= now_utc + pd.Timedelta(minutes=5)
        )
        return in_window, age_days
    return age_days <= max(0.0, float(max_age_days)), age_days


def match_topics_for_article(title: str, summary: str = "", bucket_hint: str = "") -> list[str]:
    combined = f"{title} {summary}".lower().strip()
    hits = [
        bucket
        for bucket, terms in TOPIC_BUCKETS.items()
        if any(t.lower() in combined for t in terms)
    ]
    if bucket_hint and bucket_hint not in hits:
        hits.append(bucket_hint)
    return hits


def normalize_raw_article(
    raw: Any,
    topic_bucket: str,
    search_term: str,
    now_dt: datetime | None = None,
    max_age_days: float = 14.0,
    today_only: bool = False,
    timezone_name: str = "America/New_York",
) -> dict[str, Any] | None:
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
    if not title and not summary:
        return None

    clean_title = title or summary[:140]
    provider = content.get("provider") if isinstance(content.get("provider"), dict) else {}
    publisher = str(
        provider.get("displayName")
        or content.get("publisher")
        or raw.get("publisher")
        or "Yahoo Finance"
    ).strip()

    url_obj = (
        content.get("canonicalUrl")
        if isinstance(content.get("canonicalUrl"), dict)
        else (
            content.get("clickThroughUrl")
            if isinstance(content.get("clickThroughUrl"), dict)
            else {}
        )
    )
    url = (
        sanitize_url(url_obj.get("url") or content.get("url") or raw.get("link"))
        or build_yahoo_search_url(search_term)
    )

    pub_raw = (
        content.get("pubDate")
        or content.get("displayTime")
        or raw.get("providerPublishTime")
        or ""
    )
    _, pub_date = parse_utc_timestamp(pub_raw)
    in_scope, age_days = check_article_recency(
        pub_date,
        now_dt=now_dt,
        max_age_days=max_age_days,
        today_only=today_only,
        timezone_name=timezone_name,
    )
    if not in_scope:
        return None

    matched_topics = match_topics_for_article(clean_title, summary, bucket_hint=topic_bucket)

    return {
        "title": clean_title,
        "url": url,
        "pub_date": pub_date,
        "age_days": age_days,
        "publisher": publisher,
        "summary": summary,
        "matched_topics": matched_topics,
        "fetched_at": utc_now_str(),
    }


def load_json_store(json_path: Path | str = DEFAULT_JSON_PATH) -> dict[str, Any]:
    path = Path(json_path)
    if not path.exists():
        return {
            "meta": {
                "created_at": utc_now_str(),
                "updated_at": None,
                "total_unique_articles": 0,
                "batches_saved": 0,
            },
            "topics": {},
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("topics"), dict):
            data.setdefault("meta", {})
            return data
    except Exception:
        pass
    return {
        "meta": {
            "created_at": utc_now_str(),
            "updated_at": None,
            "total_unique_articles": 0,
            "batches_saved": 0,
        },
        "topics": {},
    }


def _dedupe_key(article: dict[str, Any]) -> str:
    url = (article.get("url") or "").strip().lower()
    if url and "finance.yahoo.com/lookup/?s=" not in url:
        return f"url::{url}"
    canon = normalize_headline_key(article.get("title") or "")
    return f"title::{canon or (article.get('title') or '').strip().lower()}"


def deduplicate_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for art in articles:
        if not isinstance(art, dict):
            continue
        k = _dedupe_key(art)
        if k and k not in seen_keys:
            seen_keys.add(k)
            unique.append(art)
    return unique


def save_batch_to_json(
    batch: list[dict[str, Any]],
    topic_bucket: str,
    search_term: str,
    json_path: Path | str = DEFAULT_JSON_PATH,
) -> tuple[int, dict[str, Any]]:
    if not batch:
        return 0, load_json_store(json_path)

    path = Path(json_path)
    store = load_json_store(path)
    topics_obj: dict[str, Any] = store.setdefault("topics", {})
    bucket_obj: dict[str, Any] = topics_obj.setdefault(topic_bucket, {})
    term_list: list[dict[str, Any]] = bucket_obj.setdefault(search_term, [])

    existing_keys = {_dedupe_key(row) for row in term_list if isinstance(row, dict)}
    added = 0
    for art in deduplicate_articles(batch):
        k = _dedupe_key(art)
        if k not in existing_keys:
            existing_keys.add(k)
            term_list.append(art)
            added += 1

    all_keys: set[str] = set()
    for b_terms in topics_obj.values():
        if isinstance(b_terms, dict):
            for rows in b_terms.values():
                if isinstance(rows, list):
                    for r in rows:
                        if isinstance(r, dict):
                            all_keys.add(_dedupe_key(r))

    meta = store.setdefault("meta", {})
    meta["updated_at"] = utc_now_str()
    meta["total_unique_articles"] = len(all_keys)
    meta["batches_saved"] = int(meta.get("batches_saved", 0)) + 1

    path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    return added, store


def _search_yahoo_with_backoff(
    query: str,
    limit: int = 20,
    max_retries: int = 3,
    base_pause: float = 0.4,
) -> list[Any]:
    if yf is None or not hasattr(yf, "Search"):
        return []
    for attempt in range(max_retries):
        try:
            res = yf.Search(query, news_count=limit)
            news = getattr(res, "news", None)
            return news if isinstance(news, list) else []
        except Exception as exc:
            err_l = str(exc).lower()
            is_rate_limit = (
                "429" in err_l
                or "too many requests" in err_l
                or "rate limit" in err_l
            )
            sleep_for = (
                base_pause * (2 ** attempt) * (15.0 if is_rate_limit else 2.0)
            ) + random.uniform(0.05, 0.2)
            if attempt < max_retries - 1:
                time.sleep(sleep_for)
            else:
                return []
    return []


def collect_topics_in_batches(
    topic_buckets: dict[str, tuple[str, ...]] = TOPIC_BUCKETS,
    json_path: Path | str = DEFAULT_JSON_PATH,
    batch_size: int = 20,
    fetch_limit_per_term: int = 40,
    max_age_days: float = 14.0,
    today_only: bool = False,
    timezone_name: str = "America/New_York",
    pause_between_terms: float = 0.35,
    pause_between_topics: float = 1.0,
    pause_between_batches: float = 0.0,
    pause_only_when_added: bool = True,
    run_loop: bool = False,
    loop_pause_seconds: float = 300.0,
    max_cycles: int | None = 1,
) -> dict[str, Any]:
    """
    Collect articles across macro topic buckets and save in batches without
    5-minute sleeps between batches.
    """
    safe_batch_size = max(1, int(batch_size))
    cycle = 0

    while True:
        cycle += 1
        print(f"\n=== Cycle {cycle} started ({utc_now_str()}) ===")

        for topic_bucket, terms in topic_buckets.items():
            print(f"\n[Topic] {topic_bucket}")
            for term in terms:
                print(f"  Search term: '{term}'")
                raw_items = _search_yahoo_with_backoff(term, limit=fetch_limit_per_term)

                normalized: list[dict[str, Any]] = []
                for raw in raw_items:
                    art = normalize_raw_article(
                        raw,
                        topic_bucket=topic_bucket,
                        search_term=term,
                        max_age_days=max_age_days,
                        today_only=today_only,
                        timezone_name=timezone_name,
                    )
                    if art:
                        normalized.append(art)
                normalized = deduplicate_articles(normalized)

                if not normalized:
                    print("    -> 0 matching articles returned")
                else:
                    total_batches = (len(normalized) + safe_batch_size - 1) // safe_batch_size
                    for batch_idx, start in enumerate(
                        range(0, len(normalized), safe_batch_size), start=1
                    ):
                        chunk = normalized[start : start + safe_batch_size]
                        added, store = save_batch_to_json(
                            batch=chunk,
                            topic_bucket=topic_bucket,
                            search_term=term,
                            json_path=json_path,
                        )
                        print(
                            f"    -> Batch {batch_idx}/{total_batches}: processed {len(chunk)} items, "
                            f"added {added} new (Total unique in JSON: {store['meta']['total_unique_articles']})"
                        )
                        for idx, item in enumerate(chunk, start=1):
                            print(f"       {start + idx}. {item['title']} -> {item['url']}")

                        if pause_between_batches > 0 and (
                            (not pause_only_when_added) or (added > 0)
                        ):
                            time.sleep(float(pause_between_batches))

                if pause_between_terms > 0:
                    time.sleep(pause_between_terms + random.uniform(0.03, 0.15))

            if pause_between_topics > 0:
                time.sleep(pause_between_topics)

        store = load_json_store(json_path)
        print(
            f"=== Cycle {cycle} complete | Total unique articles stored: {store['meta'].get('total_unique_articles', 0)} ==="
        )

        if not run_loop:
            break
        if max_cycles is not None and cycle >= max_cycles:
            break
        print(f"Sleeping {loop_pause_seconds:.0f}s before next loop pass (Ctrl+C to stop)...")
        time.sleep(max(1.0, float(loop_pause_seconds)))

    return load_json_store(json_path)


def parse_stored_json(json_path: Path | str = DEFAULT_JSON_PATH) -> pd.DataFrame:
    store = load_json_store(json_path)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    for topic_bucket, terms_map in store.get("topics", {}).items():
        if not isinstance(terms_map, dict):
            continue
        for search_term, articles in terms_map.items():
            if not isinstance(articles, list):
                continue
            for art in deduplicate_articles(articles):
                k = _dedupe_key(art)
                if k in seen:
                    continue
                seen.add(k)
                all_topics = match_topics_for_article(
                    art.get("title") or "",
                    art.get("summary") or "",
                    bucket_hint=topic_bucket,
                )
                rows.append(
                    {
                        "Primary Topic": topic_bucket,
                        "Search Term": search_term,
                        "All Matched Topics": ", ".join(all_topics),
                        "Topic Count": len(all_topics),
                        "Published": art.get("pub_date") or "—",
                        "Age (Days)": art.get("age_days") if art.get("age_days") is not None else "—",
                        "Publisher": art.get("publisher") or "Yahoo Finance",
                        "Headline": art.get("title") or "—",
                        "URL": art.get("url") or "",
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=[
                "Primary Topic",
                "Search Term",
                "All Matched Topics",
                "Topic Count",
                "Published",
                "Age (Days)",
                "Publisher",
                "Headline",
                "URL",
            ]
        )
    return pd.DataFrame(rows)


def classify_fact_vs_spin(title: str, summary: str = "", article_text: str = "") -> tuple[str, str]:
    combined = f"{title or ''} {summary or ''} {article_text or ''}".strip()
    combined_l = combined.lower()

    has_spin = any(p in combined_l for p in _SPIN_SPECULATION_PHRASES)
    matched_verbs = [
        v for v in _FACT_CONCRETE_VERBS if re.search(rf"\b{re.escape(v)}\b", combined_l)
    ]
    has_quote = bool(_DIRECT_QUOTE_RE.search(combined))
    has_metric = bool(_METRIC_PATTERN.search(combined))

    if (matched_verbs or has_quote or has_metric) and not has_spin:
        reasons: list[str] = []
        if matched_verbs:
            reasons.append(f"concrete action/release ({', '.join(matched_verbs[:3])})")
        if has_quote:
            reasons.append("direct quote")
        if has_metric:
            reasons.append("hard metric/data")
        return "FACT / ACTIONABLE", "; ".join(reasons)
    if (matched_verbs or has_quote or has_metric) and has_spin:
        return "MIXED (FACT + COMMENTARY)", "reports event/data alongside forward speculation"
    return "SPIN / COMMENTARY", "speculative ('could/might'), opinion, or generic market chatter"


def classify_time_horizon(title: str, summary: str = "", article_text: str = "") -> str:
    combined_l = f"{title or ''} {summary or ''} {article_text or ''}".lower()
    imm_hits = sum(1 for t in _IMMEDIATE_SHORT_TERM_TERMS if t in combined_l)
    str_hits = sum(1 for t in _STRUCTURAL_MULTI_MONTH_TERMS if t in combined_l)

    if imm_hits > 0 and str_hits > 0:
        return "Both (Immediate Market Reaction + Structural / Multi-Month Shift)"
    if str_hits > imm_hits:
        return "Structural / Multi-Month"
    return "Immediate / Short-Term"


def build_transmission_mechanism(macro_topics: list[str], industry_signals: list[str]) -> str:
    chains: list[str] = []
    for bucket in macro_topics:
        chain = TRANSMISSION_CHAIN_MAP.get(bucket)
        if chain and chain not in chains:
            chains.append(chain)
    if not chains and industry_signals:
        chains.append(
            f"Sector shock in {', '.join(industry_signals[:2])} -> supply/demand & margin repricing -> industry earnings impact"
        )
    return (
        " || ".join(chains[:3])
        if chains
        else "Headline sentiment shift -> short-term risk appetite & positioning adjustment"
    )


def fetch_article_text_from_url(url: str, timeout_seconds: float = 5.0) -> str:
    clean_url = sanitize_url(url)
    if not clean_url or "finance.yahoo.com/lookup/?s=" in clean_url:
        return ""
    req = urllib.request.Request(
        clean_url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""

    cleaned = re.sub(
        r"<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.S | re.I,
    )
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", cleaned, flags=re.S | re.I)
    text_chunks: list[str] = []
    for p in paragraphs:
        plain = re.sub(r"<[^>]+>", " ", p)
        plain = re.sub(r"\s+", " ", unescape(plain)).strip()
        if len(plain) >= 45 and not plain.lower().startswith(
            ("cookie", "privacy policy", "terms of use", "subscribe")
        ):
            text_chunks.append(plain)
        if len(" ".join(text_chunks)) >= 3500:
            break
    return " ".join(text_chunks)[:3500]


def summarize_article_content(
    title: str,
    summary: str = "",
    url: str = "",
    fetch_full_text: bool = False,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    clean_url = sanitize_url(url) or ""
    is_lookup_fallback = (not clean_url) or ("finance.yahoo.com/lookup/?s=" in clean_url)
    fetched_text = (
        fetch_article_text_from_url(clean_url, timeout_seconds=timeout_seconds)
        if (fetch_full_text and not is_lookup_fallback)
        else ""
    )
    source_body = fetched_text or (summary or "").strip()

    if fetched_text:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", fetched_text)
            if len(s.strip()) > 25
        ]
        concise = " ".join(sentences[:3]).strip() or fetched_text[:320].strip()
        summary_source = "fetched_url"
        quality_note = (
            f"High confidence (fetched_url: {len(fetched_text)} chars extracted from direct article URL)"
        )
    elif source_body:
        concise = source_body[:320].strip()
        summary_source = "feed_summary"
        if is_lookup_fallback:
            quality_note = (
                "Medium confidence (feed_summary; link fell back to Yahoo search/lookup page "
                "instead of direct article URL)"
            )
        else:
            quality_note = (
                "Medium confidence (feed_summary; direct article URL present but full text "
                "not fetched/skipped)"
            )
    else:
        concise = f"Headline-only item: {(title or '').strip()}"
        summary_source = "headline_only"
        if is_lookup_fallback:
            quality_note = (
                "Low confidence (headline_only; link fell back to Yahoo search/lookup page "
                "instead of direct article URL)"
            )
        else:
            quality_note = "Low confidence (headline_only; no feed summary or fetched body text)"

    return {
        "article_summary": concise,
        "summary_source": summary_source,
        "is_lookup_fallback": is_lookup_fallback,
        "source_quality_note": quality_note,
        "fetched_chars": len(fetched_text),
    }


def extract_keywords_and_signals(
    title: str,
    summary: str = "",
    article_text: str = "",
    primary_topic: str = "",
) -> dict[str, Any]:
    combined = f"{title or ''} {summary or ''} {article_text or ''}".strip()
    combined_l = combined.lower()

    macro_topics = match_topics_for_article(
        title or "", f"{summary or ''} {article_text or ''}", bucket_hint=primary_topic
    )

    industry_signals: list[str] = []
    sector_impacts: list[str] = []
    for ind_name, (desc, terms) in INDUSTRY_SIGNAL_MAP.items():
        if any(re.search(rf"\b{re.escape(t)}\b", combined_l) for t in terms):
            industry_signals.append(ind_name)
            sector_impacts.append(f"{ind_name}: {desc}")

    market_economy_affected: list[str] = []
    for bucket in macro_topics:
        mapped = MARKET_ECONOMY_AFFECTED_MAP.get(bucket)
        if mapped and mapped not in market_economy_affected:
            market_economy_affected.append(mapped)

    fact_tag, fact_reason = classify_fact_vs_spin(title, summary, article_text)
    time_horizon = classify_time_horizon(title, summary, article_text)
    transmission_chain = build_transmission_mechanism(macro_topics, industry_signals)

    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", combined_l)
    freq: dict[str, int] = {}
    for w in words:
        w_clean = w.strip("-")
        if len(w_clean) >= 3 and w_clean not in _STOPWORDS:
            freq[w_clean] = freq.get(w_clean, 0) + 1

    topic_terms_matched: list[str] = []
    for b in macro_topics:
        for t in TOPIC_BUCKETS.get(b, ()):
            if t.lower() in combined_l and t.lower() not in topic_terms_matched:
                topic_terms_matched.append(t.lower())

    ranked_words = [
        k for k, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    keywords: list[str] = []
    for kw in topic_terms_matched[:6] + ranked_words[:10]:
        if kw not in keywords:
            keywords.append(kw)
        if len(keywords) >= 10:
            break

    bull_hits = sum(1 for w in _BULLISH_WORDS if re.search(rf"\b{re.escape(w)}\b", combined_l))
    bear_hits = sum(1 for w in _BEARISH_WORDS if re.search(rf"\b{re.escape(w)}\b", combined_l))
    if bull_hits > bear_hits:
        directional_tilt = "Bullish / Expansionary"
    elif bear_hits > bull_hits:
        directional_tilt = "Bearish / Risk-Off"
    else:
        directional_tilt = "Mixed / Neutral"

    metrics_found: list[str] = []
    for m in _METRIC_PATTERN.findall(combined):
        m_clean = re.sub(r"\s+", " ", m.strip())
        if m_clean not in metrics_found:
            metrics_found.append(m_clean)

    entities_found: list[str] = []
    for ent in _ENTITY_PATTERN.findall(combined):
        ent_clean = ent.strip()
        if ent_clean not in entities_found:
            entities_found.append(ent_clean)

    signal_strength = min(
        10,
        len(macro_topics) * 2
        + len(industry_signals) * 2
        + (1 if metrics_found else 0)
        + (1 if entities_found else 0),
    )

    return {
        "fact_vs_spin": fact_tag,
        "fact_reason": fact_reason,
        "time_horizon": time_horizon,
        "transmission_mechanism": transmission_chain,
        "macro_signals": ", ".join(macro_topics) if macro_topics else "General Market",
        "industry_sector_signals": ", ".join(industry_signals) if industry_signals else "Broad / Cross-Sector",
        "affected_market_economy": (
            " || ".join(market_economy_affected)
            if market_economy_affected
            else "Broad equity/macro sentiment"
        ),
        "sector_details": " | ".join(sector_impacts) if sector_impacts else "—",
        "keywords": ", ".join(keywords) if keywords else "—",
        "directional_tilt": directional_tilt,
        "key_metrics": ", ".join(metrics_found[:6]) if metrics_found else "—",
        "key_entities": ", ".join(entities_found[:6]) if entities_found else "—",
        "signal_strength_0_10": signal_strength,
    }


def _load_existing_enriched_rows(
    enriched_json_path: Path | str | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    if not enriched_json_path:
        return [], set()
    p = Path(enriched_json_path)
    if not p.exists():
        return [], set()
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        articles = payload.get("articles") if isinstance(payload, dict) else []
        if not isinstance(articles, list):
            return [], set()
        existing_rows: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for r in articles:
            if not isinstance(r, dict):
                continue
            synthetic = {"title": r.get("Headline", ""), "url": r.get("URL", "")}
            k = _dedupe_key(synthetic)
            if k and k not in seen_keys:
                seen_keys.add(k)
                existing_rows.append(r)
        return existing_rows, seen_keys
    except Exception:
        return [], set()


def enrich_stored_articles(
    json_path: Path | str = DEFAULT_JSON_PATH,
    fetch_full_text: bool = False,
    max_articles: int | None = None,
    max_url_fetches: int | None = 75,
    url_timeout_seconds: float = 5.0,
    incremental: bool = True,
    max_age_days: float | None = 14.0,
    save_enriched_json_path: Path | str | None = DEFAULT_ENRICHED_JSON_PATH,
    save_enriched_csv_path: Path | str | None = DEFAULT_ENRICHED_CSV_PATH,
) -> pd.DataFrame:
    """
    Enrich stored articles and save JSON/CSV outputs, reusing already-enriched
    articles when incremental=True.
    """
    store = load_json_store(json_path)
    existing_rows, seen_keys = (
        _load_existing_enriched_rows(save_enriched_json_path) if incremental else ([], set())
    )
    new_rows: list[dict[str, Any]] = []
    url_fetches_used = 0

    for topic_bucket, terms_map in store.get("topics", {}).items():
        if not isinstance(terms_map, dict):
            continue
        for search_term, articles in terms_map.items():
            if not isinstance(articles, list):
                continue
            for art in deduplicate_articles(articles):
                if max_age_days is not None:
                    in_win, _ = check_article_recency(
                        art.get("pub_date"),
                        max_age_days=max_age_days,
                        today_only=False,
                    )
                    if not in_win:
                        continue

                k = _dedupe_key(art)
                if k in seen_keys:
                    continue
                seen_keys.add(k)

                title = art.get("title") or ""
                summary = art.get("summary") or ""
                url = art.get("url") or ""

                allow_url_fetch = bool(fetch_full_text) and (
                    max_url_fetches is None or url_fetches_used < max_url_fetches
                )
                sum_info = summarize_article_content(
                    title=title,
                    summary=summary,
                    url=url,
                    fetch_full_text=allow_url_fetch,
                    timeout_seconds=url_timeout_seconds,
                )
                if sum_info["summary_source"] == "fetched_url":
                    url_fetches_used += 1

                sig_info = extract_keywords_and_signals(
                    title=title,
                    summary=summary,
                    article_text=sum_info["article_summary"],
                    primary_topic=topic_bucket,
                )

                new_rows.append(
                    {
                        "Primary Topic": topic_bucket,
                        "Search Term": search_term,
                        "Headline": title or "—",
                        "Summary": sum_info["article_summary"],
                        "Fact vs. Spin": sig_info["fact_vs_spin"],
                        "Fact Basis": sig_info["fact_reason"],
                        "Time Horizon": sig_info["time_horizon"],
                        "Transmission Mechanism": sig_info["transmission_mechanism"],
                        "Macro Signals": sig_info["macro_signals"],
                        "Industry / Sector Signals": sig_info["industry_sector_signals"],
                        "Affects Market / Economy": sig_info["affected_market_economy"],
                        "Keywords": sig_info["keywords"],
                        "Directional Tilt": sig_info["directional_tilt"],
                        "Key Metrics": sig_info["key_metrics"],
                        "Key Entities": sig_info["key_entities"],
                        "Signal Strength (0-10)": sig_info["signal_strength_0_10"],
                        "Confidence / Source Quality": sum_info["source_quality_note"],
                        "Summary Source": sum_info["summary_source"],
                        "Published": art.get("pub_date") or "—",
                        "URL": url,
                    }
                )
                if max_articles is not None and len(new_rows) >= max_articles:
                    break
            if max_articles is not None and len(new_rows) >= max_articles:
                break
        if max_articles is not None and len(new_rows) >= max_articles:
            break

    all_rows = existing_rows + new_rows if incremental else new_rows
    df = (
        pd.DataFrame(all_rows, columns=ENRICHED_COLUMNS)
        if all_rows
        else pd.DataFrame(columns=ENRICHED_COLUMNS)
    )

    if save_enriched_json_path:
        out_json = Path(save_enriched_json_path)
        payload = {
            "meta": {
                "generated_at": utc_now_str(),
                "source_store": str(json_path),
                "total_enriched_articles": len(all_rows),
                "newly_enriched_this_run": len(new_rows),
                "url_fetches_used": url_fetches_used,
            },
            "articles": all_rows,
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if save_enriched_csv_path:
        out_csv = Path(save_enriched_csv_path)
        df.to_csv(out_csv, index=False, encoding="utf-8")

    return df


if __name__ == "__main__":
    collect_topics_in_batches(
        batch_size=20,
        fetch_limit_per_term=40,
        max_age_days=14.0,
        today_only=False,
        timezone_name="America/New_York",
        pause_between_terms=0.35,
        pause_between_topics=1.0,
        pause_between_batches=0.0,
        pause_only_when_added=True,
        run_loop=False,
        max_cycles=1,
    )
    enriched_df = enrich_stored_articles(
        json_path=DEFAULT_JSON_PATH,
        fetch_full_text=False,
        max_url_fetches=75,
        url_timeout_seconds=5.0,
        incremental=True,
        max_age_days=14.0,
        save_enriched_json_path=DEFAULT_ENRICHED_JSON_PATH,
        save_enriched_csv_path=DEFAULT_ENRICHED_CSV_PATH,
    )
    print(
        f"\nSaved {len(enriched_df)} enriched articles to "
        f"{DEFAULT_ENRICHED_JSON_PATH} and {DEFAULT_ENRICHED_CSV_PATH}."
    )