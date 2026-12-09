"""
Yahoo Finance Deep-Dive Builder (yahoo_deep_dive.json)
-------------------------------------------------------
Setup (run in VS Code terminal if needed):
    pip install requests beautifulsoup4

Usage:
    python yahoo_topic_news_deep_dive_2.py
    python yahoo_topic_news_deep_dive_2.py --fetch-missing   # Optional live fetch for short/blocked items

Troubleshooting:
    - Input defaults to `yahoo_topic_news_store.json` in the working directory;
      if missing, it falls back to `yahoo_deep_dive.json` if present.
    - If Yahoo Finance blocks or returns short/paywalled bodies, fetch_status is
      marked "short_or_blocked" and headline/summary fallback is used cleanly.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup


INPUT_STORE_FILE = Path("yahoo_topic_news_store.json")
FALLBACK_DEEP_DIVE_FILE = Path("yahoo_deep_dive.json")
OUTPUT_FILE = Path("yahoo_deep_dive.json")

MAX_AGE_DAYS = 7.0
BATCH_SIZE = 5
MAX_BATCHES = 20
TARGET_ARTICLES = 100
MIN_BODY_WORDS = 35

SIGNAL_BUCKETS = ("macro", "market", "economy", "households")

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# ---------------------------------------------------------------------------
# 1. PRE-EXTRACTION BOILERPLATE, DUPLICATE & TRUNCATION CLEANER
# ---------------------------------------------------------------------------

BOILERPLATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"this story was originally published on\s+[^.]+\.", re.IGNORECASE),
    re.compile(r"to receive daily news and (?:insights|analysis),\s*subscribe to[^.]*\.", re.IGNORECASE),
    re.compile(r"join\s+[\d,]+\+?\s+commercial real estate professionals[^.]*\.", re.IGNORECASE),
    re.compile(r"our analysts just identified a stock with the potential to be the next nvidia[^.]*\.", re.IGNORECASE),
    re.compile(r"tell us how you invest and we'll show you why it's our #1 pick[^.]*\.", re.IGNORECASE),
    re.compile(r"americans who work with a financial advisor have saved more than twice as much[^.]*\.", re.IGNORECASE),
    re.compile(r"smartasset's free quiz matches you with up to three vetted fiduciary advisors[^.]*\.", re.IGNORECASE),
    re.compile(r"building a portfolio and living off one are two completely different skills[^.]*\.", re.IGNORECASE),
    re.compile(r"the definitive guide to retirement income helps with[^.]*\.", re.IGNORECASE),
    re.compile(r"that is exactly what the definitive guide to retirement income helps answer\.?", re.IGNORECASE),
    re.compile(r"read more:\s*what is the fdic[^.]*\??", re.IGNORECASE),
    re.compile(r"read more:\s*how much do you really need to save for retirement\??", re.IGNORECASE),
    re.compile(r"key topics covered:\s*[\d.\sA-Za-z&/-]+(?:executive summary|market landscape)?", re.IGNORECASE),
    re.compile(r"\b\d+\.\d+(?:\.\d+)?\s+[A-Z][A-Z\s&/-]{4,}", re.IGNORECASE),
    re.compile(r"view original content:\s*https?://\S+", re.IGNORECASE),
    re.compile(
        r"(?:^|\s)(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},\s+\d{4}\s*"
        r"\(?(?:GLOBE NEWSWIRE|/PRNewswire/|/CNW/|Newsfile Corp\.)\)?\s*[-–—]*\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*\d{1,2},\s*202\d\s*\(?(?:GLOBE NEWSWIRE|/PRNewswire/|/CNW/)\)?\s*[-–—]*\s*", re.IGNORECASE),
    re.compile(r"\bread:\s*this problem is what\b\s*", re.IGNORECASE),
]

GARBAGE_SENTENCE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?:none identified|insufficient full text fetched)$", re.IGNORECASE),
    re.compile(r"^(?:read more|also,\s*check the strategy's top five holdings|exclusive:)", re.IGNORECASE),
    re.compile(r"\b(?:newsletter|subscribe|fiduciary advisors|retirement income)\b", re.IGNORECASE),
    re.compile(r"^\d+\.\d+(?:\.\d+)?\s+[A-Z0-9\s,&/-]{6,}$"),
]


def clean_text_pre_extraction(raw_text: str) -> str:
    """Clean whitespace, wire headers, promo/newsletter boilerplate, and mid-word cuts."""
    if not raw_text:
        return ""

    text = raw_text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()

    for pat in BOILERPLATE_PATTERNS:
        text = pat.sub(" ", text)

    # Normalize currency prefixes like "US$ 2.2 Billion" or "$ 19.4 Billion"
    text = re.sub(r"\b(?:US|CA|HK|A|C)\$\s*", "$", text, flags=re.IGNORECASE)
    text = re.sub(r"\$\s+(?=\d)", "$", text)

    # Remove dangling truncated fragments at the end of extracted text
    text = re.sub(r"\s+[A-Za-z]{1,4}-$", "", text)
    text = re.sub(
        r"\s+(?:and|or|the|a|an|of|to|in|for|with|on|by|from|at|as|into|their|its|his|her)$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_clean_sentences(text: str, deduplicate: bool = True) -> list[str]:
    """Split cleaned text into substantive, deduplicated, non-truncated sentences."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    cleaned: list[str] = []
    seen: set[str] = set()

    for p in parts:
        s = re.sub(r"\s+", " ", p).strip(" \t\r\n-–—•|")
        if len(s) < 28:
            continue
        if re.search(r"[A-Za-z]{2,}-$", s):
            continue
        if re.search(r"\b[A-Za-z]{1,2}\.$", s):
            continue
        if any(gp.search(s) for gp in GARBAGE_SENTENCE_PATTERNS):
            continue

        norm = re.sub(r"\W+", " ", s.lower()).strip()
        if deduplicate:
            if norm in seen:
                continue
            seen.add(norm)
        cleaned.append(s)

    return cleaned


# ---------------------------------------------------------------------------
# 2. OPTIONAL LIVE YAHOO FINANCE FETCHER (FOR SHORT/BLOCKED ARTICLES)
# ---------------------------------------------------------------------------

def fetch_yahoo_article_body(url: str, timeout: float = 10.0) -> str:
    """Attempt to fetch clean paragraph text from a Yahoo Finance article URL."""
    if not url:
        return ""
    try:
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
        if resp.status_code != 200 or not resp.text:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        containers = soup.select("div.caas-body p, article p, main p")
        paragraphs = [
            re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
            for tag in containers
            if len(tag.get_text(" ", strip=True)) > 35
        ]
        # Deduplicate adjacent/repeated paragraphs
        unique_paras: list[str] = []
        seen: set[str] = set()
        for para in paragraphs:
            key = para.lower()
            if key not in seen:
                seen.add(key)
                unique_paras.append(para)
        return clean_text_pre_extraction(" ".join(unique_paras))
    except requests.RequestException:
        return ""


# ---------------------------------------------------------------------------
# 3. TIGHTER TOPIC & BUCKET MATCHING (PREVENTING FALSE POSITIVES)
# ---------------------------------------------------------------------------

TOPIC_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "fed_rates_bonds": [
        re.compile(r"\b(?:federal reserve|the fed|fomc|powell|warsh|interest rates?|rate hike|rate cut|basis points|bps|sofr|treasury|treasuries|yields?|bond market|revenue bonds|sovereign)\b", re.I),
    ],
    "inflation_prices": [
        re.compile(r"\b(?:inflation|cpi|pce|consumer prices?|producer prices?|price index|pricing pressure|cost pressures?|margin pressure|commodity prices?)\b", re.I),
    ],
    "high_yield_credit": [
        re.compile(r"\b(?:leveraged loan|term loan b|tlb|high[- ]yield|junk[- ]rated|credit spread|baa10y|dscr|covenant|oid|default risk)\b", re.I),
    ],
    "oil_mines_commodities_copper": [
        re.compile(r"\b(?:crude oil|brent|wti|opec\+?|refining margin|crack spreads?|natural gas|lng|uranium|lithium|copper|cobalt|nickel|boron|mining|minerals?|drillship|offshore)\b", re.I),
    ],
    "economy_growth_industry": [
        re.compile(r"\b(?:gdp|industrial output|industrial turnover|manufacturing|pmi|supply chain|capex|capital spending|recession|slowdown|economic growth)\b", re.I),
    ],
    "labor_housing_indirect": [
        re.compile(r"\b(?:housing|homebuilders?|multifamily|apartment loans?|rental housing|rent control|eviction|mortgage|unemployment|jobless claims|wages?|labor costs?|workforce|medicare|medicaid|social security)\b", re.I),
    ],
    "politics_policy_taxes": [
        re.compile(r"\b(?:congress|senate|white house|legislation|ordinance|law|tax(?:es|ation)?|tariff|export control|customs|cbp|fda|sec|occ|fdic|ciro|election|coalition|government)\b", re.I),
    ],
    "world_geopolitics": [
        re.compile(r"\b(?:geopolitic(?:al|s)|china|taiwan|europe|eu\b|spain|uk\b|britain|canada|mexico|namibia|red sea|hormuz|bab el-mandeb|sanctions?|cross-border|overseas)\b", re.I),
    ],
    "logistics_shipping_transport": [
        re.compile(r"\b(?:shipping|freight|trucking|logistics|port|maritime|tanker|rail|airports?|enplanement|supply chains?|cold[- ]chain)\b", re.I),
    ],
    "sovereign_banking_liquidity_stress": [
        re.compile(r"\b(?:bank failure|failed bank|seized|receivership|undercapitalized|liquidity|deposit run|noncurrent|nonaccrual|credit stress)\b", re.I),
    ],
    "cyber_infrastructure_outages": [
        re.compile(r"\b(?:cyber(?:security)?|ransomware|data center|grid|power infrastructure|outage|breach)\b", re.I),
    ],
    "weather_power_storms_shortages": [
        re.compile(r"\b(?:wildfire|storm|hurricane|flood|drought|extreme weather|power outage|shortages?|water infrastructure)\b", re.I),
    ],
    "immigration_people_actions": [
        re.compile(r"\b(?:immigrat(?:ion|e)|visa|border|migrant|work permit|labor migration)\b", re.I),
    ],
}

FALSE_POSITIVE_GUARDS: list[tuple[str, re.Pattern[str], re.Pattern[str]]] = [
    (
        "politics_policy_taxes",
        re.compile(r"\bbill ackman\b", re.I),
        re.compile(r"\b(?:congress|senate|white house|legislation|law|tax|bill passed|bill into law)\b", re.I),
    ),
    (
        "labor_housing_indirect",
        re.compile(r"\b(?:wardrobe|cupboard|furniture|appliance)s?\s+(?:on\s+)?rent\b", re.I),
        re.compile(r"\b(?:housing|apartment|landlord|tenant|mortgage|eviction|real estate)\b", re.I),
    ),
    (
        "labor_housing_indirect",
        re.compile(r"\b(?:wrong-house|tort claims|truck accident claims)\b", re.I),
        re.compile(r"\b(?:housing|rent|mortgage|unemployment|medicare|social security)\b", re.I),
    ),
]

BUCKET_CUES: dict[str, list[re.Pattern[str]]] = {
    "macro": [
        re.compile(r"\b(?:federal reserve|the fed|central bank|interest rates?|rate hike|rate cut|inflation|cpi|pce|treasury|yield|sovereign|fiscal|gdp|monetary|sofr|basis points|bps)\b", re.I),
    ],
    "market": [
        re.compile(r"\b(?:s&p 500|nasdaq|russell|ibex|stock|shares|etf|spy|mag[s]?|valuation|p/e|forward earnings|market cap|bond|credit spread|yield to maturity|oid|trading|rally|selloff|pullback|dividend|payout)\b", re.I),
    ],
    "economy": [
        re.compile(r"\b(?:industrial|manufacturing|exports?|imports?|supply chain|trade|production|output|throughput|capacity|freight|logistics|energy|oil|gas|commodit(?:y|ies)|construction|capex|revenues?|margins?)\b", re.I),
    ],
    "households": [
        re.compile(r"\b(?:consumers?|shoppers?|households?|retirees?|retirement|social security|medicare|medicaid|roth|ira|rmd|rent|tenants?|homeowners?|housing|wages?|payroll|medical costs?|insurance)\b", re.I),
    ],
}


def match_topics_strict(title: str, summary: str, body: str, store_topics: list[str]) -> list[str]:
    """Match topics using word boundaries and anti-false-positive guards."""
    combined = f"{title}\n{summary}\n{body[:2500]}".strip()
    matched: set[str] = set()

    for topic, patterns in TOPIC_PATTERNS.items():
        if any(pat.search(combined) for pat in patterns):
            matched.add(topic)

    for st in store_topics:
        if st in TOPIC_PATTERNS and any(pat.search(combined) for pat in TOPIC_PATTERNS[st]):
            matched.add(st)

    for topic, trigger_pat, required_support_pat in FALSE_POSITIVE_GUARDS:
        if topic in matched and trigger_pat.search(combined) and not required_support_pat.search(combined):
            matched.discard(topic)

    return sorted(matched)


# ---------------------------------------------------------------------------
# 4. SIGNAL EVIDENCE & CLEAN FINANCIAL FIGURES
# ---------------------------------------------------------------------------

def build_tight_signal_evidence(
    summary: str,
    body: str,
    fetch_status: str,
) -> dict[str, list[str]]:
    """Extract high-signal, non-boilerplate, non-fragment evidence sentences per bucket."""
    if fetch_status != "ok" or len(body.split()) < MIN_BODY_WORDS:
        return {b: ["Insufficient full text fetched"] for b in SIGNAL_BUCKETS}

    sentences = split_clean_sentences(f"{summary} {body}", deduplicate=True)
    evidence: dict[str, list[str]] = {b: [] for b in SIGNAL_BUCKETS}
    seen_sentences: set[str] = set()

    for sent in sentences:
        norm = sent.lower()
        if norm in seen_sentences:
            continue

        has_number_or_metric = bool(
            re.search(
                r"(?:\$|€|£|¥|₹|\d+(?:\.\d+)?%|\bbps\b|\bbasis points\b|\bCAGR\b|\bP/E\b|\bSOFR\b)",
                sent,
                re.I,
            )
        )
        matched_buckets = [
            b for b in SIGNAL_BUCKETS
            if any(cue.search(sent) for cue in BUCKET_CUES[b])
        ]
        if not matched_buckets:
            continue

        if not has_number_or_metric and not re.search(
            r"\b(?:rose|fell|dropped|climbed|gained|cut|hike|hikes|raised|lowered|contracted|expanded|default|seized|closed|tariff|ban|mandate|yield|spread|inflation|recession)\b",
            sent,
            re.I,
        ):
            continue

        seen_sentences.add(norm)
        for b in matched_buckets:
            if len(evidence[b]) < 2:
                evidence[b].append(sent)

    for b in SIGNAL_BUCKETS:
        if not evidence[b]:
            evidence[b] = ["None identified"]

    return evidence


FIGURE_PATTERN = re.compile(
    r"(?:"
    r"(?:US\$|CA\$|HK\$|A\$|C\$|₹|\$|€|£)\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:billion|million|trillion|bn|m|b|k)\b)?"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|\b\d+(?:\.\d+)?\s*(?:basis points|bps)\b"
    r"|\bS\+\d{2,4}\b"
    r"|\b\d+(?:\.\d+)?x\b"
    r")",
    re.IGNORECASE,
)

INVALID_FIGURE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^\$\s*20[123]\d$", re.IGNORECASE),  # Stripped dollar amount colliding with a year (e.g. "$2025", "$2031")
    re.compile(r"^\$\s*20[123]$", re.IGNORECASE),    # Truncated year prefix like "$202", "$203"
    re.compile(r"^\$?\s*0(?:\.0+)?%$"),
]


def extract_clean_figures_and_terms(text: str, max_items: int = 20) -> list[str]:
    """Extract clean numbers, percentages, spreads, multiples, and financial terms."""
    cleaned_source = clean_text_pre_extraction(text)
    raw_matches = FIGURE_PATTERN.findall(cleaned_source)

    results: list[str] = []
    seen: set[str] = set()

    for match in raw_matches:
        item = re.sub(r"\s+", " ", match).strip()
        item = re.sub(r"^(?:US|CA|HK|A|C)\$", "$", item, flags=re.I)
        item = re.sub(r"\$\s+", "$", item)

        if any(bad.search(item) for bad in INVALID_FIGURE_PATTERNS):
            continue

        key = item.lower().replace(" ", "")
        if key in seen:
            continue
        seen.add(key)
        results.append(item)
        if len(results) >= max_items:
            break

    return results


# ---------------------------------------------------------------------------
# SCORING & DEEP-DIVE ASSEMBLY
# ---------------------------------------------------------------------------

def score_article(
    source_name: str,
    is_press_release: bool,
    fetch_status: str,
    evidence: dict[str, list[str]],
    matched_topics: list[str],
) -> dict[str, Any]:
    matched_buckets = sum(
        1 for b in SIGNAL_BUCKETS
        if evidence[b] and evidence[b][0] not in ("None identified", "Insufficient full text fetched")
    )

    score = matched_buckets * 3 + min(len(matched_topics), 3)
    noise_reasons: list[str] = []

    if fetch_status != "ok":
        score -= 4
        noise_reasons.append("Full article body not fetched or too short")
    if is_press_release:
        score -= 2
        noise_reasons.append("Press release / wire distribution")
    if source_name in {"GlobeNewswire", "PR Newswire", "Business Wire", "CNW Group"} and matched_buckets <= 1:
        score -= 2
        noise_reasons.append("Low-signal wire / promotional item")

    if not noise_reasons:
        noise_reasons.append("None flagged")

    is_low_signal = (fetch_status != "ok") or (score <= 0) or (is_press_release and matched_buckets == 0)
    if is_low_signal:
        tier = "Low Signal / Wire Noise"
    elif score >= 6 and matched_buckets >= 2:
        tier = "High Signal"
    else:
        tier = "Moderate Signal"

    return {
        "signal_tier": tier,
        "signal_priority_score": score,
        "matched_signal_buckets": matched_buckets,
        "is_low_signal_noise": is_low_signal,
        "noise_reasons": noise_reasons,
    }


def build_deep_dive_entry(item: dict[str, Any], fetch_missing: bool = False) -> dict[str, Any]:
    hl = dict(item.get("high_level_info", {}))
    src = dict(item.get("source_and_credibility", {}))
    dd_old = item.get("deep_dive", {})

    title = clean_text_pre_extraction(hl.get("title", ""))
    raw_summary = item.get("article_summary", "")
    raw_body = " ".join(
        part for part in [
            dd_old.get("opening_and_context", ""),
            dd_old.get("core_mechanics_and_details", ""),
            dd_old.get("implications_and_risks", ""),
        ]
        if part and "No additional body paragraphs extracted" not in part and "Body text unavailable" not in part
    )

    clean_summary = clean_text_pre_extraction(raw_summary)
    clean_body = clean_text_pre_extraction(raw_body)
    fetch_status = hl.get("fetch_status", "ok")

    if fetch_missing and (fetch_status != "ok" or len(clean_body.split()) < MIN_BODY_WORDS):
        fetched_body = fetch_yahoo_article_body(hl.get("url", ""))
        if len(fetched_body.split()) >= MIN_BODY_WORDS:
            clean_body = fetched_body
            fetch_status = "ok"
            time.sleep(0.5)

    if fetch_status != "ok" or len(clean_body.split()) < MIN_BODY_WORDS:
        fetch_status = "short_or_blocked"
        hl["fetch_status"] = "short_or_blocked"
        evidence = {b: ["Insufficient full text fetched"] for b in SIGNAL_BUCKETS}
        figures: list[str] = []
        opening = f"Body text unavailable; headline context only: {title}"
        mechanics = "No additional body paragraphs extracted."
        implications = "Evaluate downstream impact on pricing, credit/rate sensitivity, and demand durability."
        word_count = len(title.split())
    else:
        # Deduplicate body sentences first so opening/mechanics/implications do not repeat
        body_sentences = split_clean_sentences(clean_body, deduplicate=True)
        summary_sentences = [
            s for s in split_clean_sentences(clean_summary, deduplicate=True)
            if re.sub(r"\W+", " ", s.lower()).strip()
            not in {re.sub(r"\W+", " ", b.lower()).strip() for b in body_sentences}
        ]
        combined_sentences = body_sentences or summary_sentences

        opening = " ".join(combined_sentences[:2]) if combined_sentences else clean_summary
        mechanics = " ".join(combined_sentences[2:6]) if len(combined_sentences) > 2 else opening
        implications = " ".join(combined_sentences[6:10]) if len(combined_sentences) > 6 else mechanics

        evidence = build_tight_signal_evidence(clean_summary, clean_body, fetch_status)
        figures = extract_clean_figures_and_terms(f"{title} {clean_summary} {clean_body}")
        word_count = len(clean_body.split())

    store_topics = hl.get("store_topics", [])
    hl["matched_topics"] = match_topics_strict(title, clean_summary, clean_body, store_topics)

    news_source = src.get("news_source", "Not listed")
    is_pr = bool(src.get("is_press_release", False))
    relevance = score_article(news_source, is_pr, fetch_status, evidence, hl["matched_topics"])

    what_to_verify = (
        "Press release wire item: verify claims and terms directly against the primary issuer or rating agency release."
        if is_pr
        else "Verify exact figures, contract/debt terms, or tax/rating rules against primary filings, issuer releases, or official data."
    )

    return {
        "high_level_info": {**hl, "title": title},
        "source_and_credibility": src,
        "signal_relevance": relevance,
        "article_summary": clean_summary or title,
        "signal_evidence": evidence,
        "deep_dive": {
            "full_text_word_count": word_count,
            "key_figures_and_terms": figures,
            "opening_and_context": opening,
            "core_mechanics_and_details": mechanics,
            "implications_and_risks": implications,
            "what_to_verify": what_to_verify,
        },
    }


def load_source_articles() -> list[dict[str, Any]]:
    source_path = INPUT_STORE_FILE if INPUT_STORE_FILE.exists() else FALLBACK_DEEP_DIVE_FILE
    if not source_path.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_STORE_FILE} or {FALLBACK_DEEP_DIVE_FILE} in {Path.cwd()}."
        )
    data = json.loads(source_path.read_text(encoding="utf-8"))
    return data.get("articles", [])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cleaned Yahoo Finance deep-dive JSON.")
    parser.add_argument(
        "--fetch-missing",
        action="store_true",
        help="Optionally fetch Yahoo Finance article HTML for short/blocked entries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_articles = load_source_articles()
    processed = [build_deep_dive_entry(art, fetch_missing=args.fetch_missing) for art in raw_articles]

    output_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "max_age_days": MAX_AGE_DAYS,
            "batch_size": BATCH_SIZE,
            "max_batches": MAX_BATCHES,
            "target_articles": TARGET_ARTICLES,
            "total_articles_in_file": len(processed),
        },
        "articles": processed,
    }

    OUTPUT_FILE.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    tier_counts: dict[str, int] = {}
    ok_count = 0
    for art in processed:
        tier = art["signal_relevance"]["signal_tier"]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if art["high_level_info"]["fetch_status"] == "ok":
            ok_count += 1

    print(f"Wrote {len(processed)} cleaned articles to {OUTPUT_FILE.resolve()} (ok={ok_count}, tiers={tier_counts})")


if __name__ == "__main__":
    main()