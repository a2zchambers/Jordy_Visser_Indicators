"""
sector_context.py — Phase 3: Industry & Sector Conditions Overlay for the Jordy Visser Macro Framework.

Setup & Usage in VS Code:
  1. Save this file at:
       Code_Modules/Logic/sector_context.py
  2. Required packages:
       pip install pandas numpy yfinance
  3. Standalone smoke test from VS Code terminal:
       python Code_Modules/Logic/sector_context.py
  4. Orchestrator integration in app.py:
       from Code_Modules.Logic.sector_context import (
           build_phase3_sector_overlay,
           to_sector_overlay_dataframe,
       )
       sector_overlay = build_phase3_sector_overlay(
           macro_context=ctx,
           top10_filtered=top10_view,
           raw_data=enriched_raw,
       )
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]

# Safe path resolution for both script execution and Streamlit orchestrator imports
try:
    ROOT_DIR = Path(__file__).resolve().parents[2]
except (NameError, IndexError):
    ROOT_DIR = Path.cwd()

DEFAULT_CACHE_PATH = ROOT_DIR / "Parsed_Data" / "sector_etf_trends.json"

KNOWN_SEMICONDUCTOR_TICKERS = {
    "NVDA", "AVGO", "AMD", "MU", "INTC", "QCOM", "TXN", "AMAT", "LRCX", "KLAC",
    "MRVL", "ADI", "NXPI", "ON", "MPWR", "SMCI", "ARM", "ASML", "TSM", "2330",
    "2330-TW", "2454", "2454-TW", "005930", "005930-KS", "000660", "000660-KS",
}

# Canonical Sector / Industry -> Proxy ETF, Keywords, Up/Down Catalysts & Macro Sensitivities
SECTOR_DRIVER_REGISTRY: dict[str, dict[str, Any]] = {
    "Technology": {
        "etf": "XLK",
        "cyclicality": "Growth / Cyclical",
        "keywords": [
            "AI capex",
            "hyperscaler spend",
            "cloud migration",
            "enterprise software",
            "pricing power",
            "multiple expansion",
            "compute demand",
            "operating leverage",
        ],
        "bull_catalysts": [
            "Falling or stable real/long-end Treasury yields supporting long-duration equity multiples",
            "Accelerating enterprise IT budgets and hyperscaler AI/cloud infrastructure spending",
            "Expanding operating/gross margins and strong free cash flow conversion",
        ],
        "bear_catalysts": [
            "Sharp spike in real yields or discount rates compressing high-multiple growth names",
            "Hyperscaler capex digestion pauses or slowing AI/software return on investment",
            "Narrowing market breadth while mega-cap leadership becomes crowded",
        ],
        "rate_sensitivity": "High (Long-duration cash flows; sensitive to real yields & 10Y)",
        "credit_sensitivity": "Low–Moderate (Mega-cap balance sheets strong; high-beta software credit-sensitive)",
        "margin_drivers": "AI capex intensity, cloud seat expansion, gross margin mix, FX translation",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["high_stress"],
    },
    "Information Technology": {
        "etf": "XLK",
        "cyclicality": "Growth / Cyclical",
        "keywords": [
            "AI capex",
            "hyperscaler spend",
            "cloud migration",
            "enterprise software",
            "pricing power",
            "multiple expansion",
            "compute demand",
            "operating leverage",
        ],
        "bull_catalysts": [
            "Falling or stable real/long-end Treasury yields supporting long-duration equity multiples",
            "Accelerating enterprise IT budgets and hyperscaler AI/cloud infrastructure spending",
            "Expanding operating/gross margins and strong free cash flow conversion",
        ],
        "bear_catalysts": [
            "Sharp spike in real yields or discount rates compressing high-multiple growth names",
            "Hyperscaler capex digestion pauses or slowing AI/software return on investment",
            "Narrowing market breadth while mega-cap leadership becomes crowded",
        ],
        "rate_sensitivity": "High (Long-duration cash flows; sensitive to real yields & 10Y)",
        "credit_sensitivity": "Low–Moderate (Mega-cap balance sheets strong; high-beta software credit-sensitive)",
        "margin_drivers": "AI capex intensity, cloud seat expansion, gross margin mix, FX translation",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["high_stress"],
    },
    "Semiconductors": {
        "etf": "SOXX",
        "cyclicality": "High-Beta Cyclical",
        "keywords": [
            "semiconductors",
            "HBM / DRAM",
            "wafer utilization",
            "foundry capex",
            "data center buildout",
            "inventory cycle",
            "export controls",
            "book-to-bill",
        ],
        "bull_catalysts": [
            "Rising DRAM/HBM/NAND pricing and healthy inventory destocking across end markets",
            "Sustained data-center and edge-AI silicon orders with strong foundry utilization",
            "SOXX holding above key moving averages with broad chip participation",
        ],
        "bear_catalysts": [
            "Customer inventory digestion, order cancellations, or falling memory/logic ASPs",
            "Tighter export restrictions or supply-chain bottlenecks disrupting shipments",
            "Capex overbuild leading to future oversupply or margin compression",
        ],
        "rate_sensitivity": "High (Multiple sensitivity + hyperscaler capex cycle)",
        "credit_sensitivity": "Moderate (Inventory cycle & foundry capex financing)",
        "margin_drivers": "Wafer utilization, HBM/DRAM pricing, fab depreciation, export controls",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Financials": {
        "etf": "XLF",
        "cyclicality": "Cyclical / Credit-Sensitive",
        "keywords": [
            "net interest margin",
            "yield curve",
            "credit spreads",
            "loan growth",
            "capital markets",
            "delinquencies",
            "charge-offs",
            "buybacks",
        ],
        "bull_catalysts": [
            "Steepening yield curve and resilient net interest margins (NIM) with disciplined deposit betas",
            "Tight or compressing BAA-10Y credit spreads and contained consumer/commercial delinquencies",
            "Rebounding investment banking fees, IPO/M&A activity, and capital return (dividends/buybacks)",
        ],
        "bear_catalysts": [
            "Widening credit spreads (CP1 stress) or rising loan loss provisions and charge-offs",
            "Inverted or flattening yield curve compressing net interest income",
            "Sharp economic slowdown reducing loan demand and capital markets volumes",
        ],
        "rate_sensitivity": "High (Yield curve 2s10s slope, deposit betas, net interest margin)",
        "credit_sensitivity": "High (BAA10Y spread widening, commercial real estate & C&I charge-offs)",
        "margin_drivers": "Net interest income (NII), capital markets advisory fees, credit loss provisions",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Financial Services": {
        "etf": "XLF",
        "cyclicality": "Cyclical / Credit-Sensitive",
        "keywords": [
            "net interest margin",
            "yield curve",
            "credit spreads",
            "loan growth",
            "capital markets",
            "delinquencies",
            "charge-offs",
            "buybacks",
        ],
        "bull_catalysts": [
            "Steepening yield curve and resilient net interest margins (NIM) with disciplined deposit betas",
            "Tight or compressing BAA-10Y credit spreads and contained consumer/commercial delinquencies",
            "Rebounding investment banking fees, IPO/M&A activity, and capital return (dividends/buybacks)",
        ],
        "bear_catalysts": [
            "Widening credit spreads (CP1 stress) or rising loan loss provisions and charge-offs",
            "Inverted or flattening yield curve compressing net interest income",
            "Sharp economic slowdown reducing loan demand and capital markets volumes",
        ],
        "rate_sensitivity": "High (Yield curve 2s10s slope, deposit betas, net interest margin)",
        "credit_sensitivity": "High (BAA10Y spread widening, commercial real estate & C&I charge-offs)",
        "margin_drivers": "Net interest income (NII), capital markets advisory fees, credit loss provisions",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Health Care": {
        "etf": "XLV",
        "cyclicality": "Defensive",
        "keywords": [
            "medical loss ratio",
            "reimbursement",
            "drug pricing",
            "clinical pipeline",
            "procedure volume",
            "patent cliff",
            "defensive cash flow",
            "GLP-1 / medtech",
        ],
        "bull_catalysts": [
            "Defensive rotation during macro uncertainty or rising jobless claims/volatility",
            "Stabilizing Medicare/Medicaid reimbursement and controlled medical loss ratios (MLR)",
            "Positive clinical trial readouts, drug approvals, and steady healthcare utilization",
        ],
        "bear_catalysts": [
            "Adverse healthcare policy, drug pricing pressure, or reimbursement cuts",
            "Spike in medical utilization / MLR squeezing managed-care margins",
            "Major clinical setbacks, patent expirations, or risk-on rotation out of defensives",
        ],
        "rate_sensitivity": "Low–Moderate (Defensive cash flows; biotech sub-sector rate-sensitive)",
        "credit_sensitivity": "Low (Non-discretionary demand; pre-revenue biotech relies on capital markets)",
        "margin_drivers": "Payer reimbursement, medical loss ratios (MLR), R&D spend, patent cliffs",
        "favored_regimes": ["cautious", "elevated", "high_stress"],
        "caution_regimes": [],
    },
    "Healthcare": {
        "etf": "XLV",
        "cyclicality": "Defensive",
        "keywords": [
            "medical loss ratio",
            "reimbursement",
            "drug pricing",
            "clinical pipeline",
            "procedure volume",
            "patent cliff",
            "defensive cash flow",
            "GLP-1 / medtech",
        ],
        "bull_catalysts": [
            "Defensive rotation during macro uncertainty or rising jobless claims/volatility",
            "Stabilizing Medicare/Medicaid reimbursement and controlled medical loss ratios (MLR)",
            "Positive clinical trial readouts, drug approvals, and steady healthcare utilization",
        ],
        "bear_catalysts": [
            "Adverse healthcare policy, drug pricing pressure, or reimbursement cuts",
            "Spike in medical utilization / MLR squeezing managed-care margins",
            "Major clinical setbacks, patent expirations, or risk-on rotation out of defensives",
        ],
        "rate_sensitivity": "Low–Moderate (Defensive cash flows; biotech sub-sector rate-sensitive)",
        "credit_sensitivity": "Low (Non-discretionary demand; pre-revenue biotech relies on capital markets)",
        "margin_drivers": "Payer reimbursement, medical loss ratios (MLR), R&D spend, patent cliffs",
        "favored_regimes": ["cautious", "elevated", "high_stress"],
        "caution_regimes": [],
    },
    "Energy": {
        "etf": "XLE",
        "cyclicality": "Commodity Cyclical",
        "keywords": [
            "WTI / Brent crude",
            "refining crack spreads",
            "OPEC+ supply",
            "free cash flow",
            "rig count",
            "LNG / natural gas",
            "inflation hedge",
            "capital discipline",
        ],
        "bull_catalysts": [
            "Higher crude oil, natural gas, or refining crack spreads backed by OPEC+ supply discipline",
            "Sticky inflation or geopolitical supply disruptions increasing energy's inflation-hedge appeal",
            "Strong free cash flow generation funding shareholder buybacks and variable/base dividends",
        ],
        "bear_catalysts": [
            "Falling crude/natural gas prices or collapsing refining crack spreads",
            "Global growth slowdown or rising non-OPEC supply creating oversupply",
            "Sharp USD rally or renewed capex inflation eroding producer returns",
        ],
        "rate_sensitivity": "Low (Inflation hedge; responds to nominal growth & USD strength)",
        "credit_sensitivity": "Moderate (Commodity price floor determines E&P free cash flow & HY spreads)",
        "margin_drivers": "WTI/Brent crude spreads, refining crack spreads, OPEC+ supply, service cost inflation",
        "favored_regimes": ["risk_on", "elevated"],
        "caution_regimes": ["high_stress"],
    },
    "Industrials": {
        "etf": "XLI",
        "cyclicality": "Cyclical",
        "keywords": [
            "ISM / PMI orders",
            "capex & reshoring",
            "order backlog",
            "freight & rail",
            "aerospace & defense",
            "industrial automation",
            "input cost pass-through",
            "infrastructure spend",
        ],
        "bull_catalysts": [
            "Expanding manufacturing PMI, rising order backlogs, and industrial/infrastructure capex",
            "Healthy freight volumes and aerospace/defense demand with strong pricing power",
            "Copper/Gold ratio trending higher alongside stable credit spreads",
        ],
        "bear_catalysts": [
            "Contracting industrial activity, falling order backlogs, or freight recessions",
            "Higher financing costs slowing corporate capex or supply-chain/labor cost spikes",
            "Widening credit spreads or macro growth scare hurting cyclical earnings",
        ],
        "rate_sensitivity": "Moderate (Capex financing costs, reshoring & infrastructure backlog)",
        "credit_sensitivity": "Moderate–High (PMI new orders, freight volumes & corporate capex credit)",
        "margin_drivers": "Steel/copper input costs, skilled labor wages, backlog pricing power, supply chains",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["high_stress"],
    },
    "Consumer Discretionary": {
        "etf": "XLY",
        "cyclicality": "Consumer Cyclical",
        "keywords": [
            "real wage growth",
            "jobless claims",
            "consumer credit",
            "same-store sales",
            "promotional discounting",
            "housing & auto rates",
            "e-commerce & travel",
            "discretionary spend",
        ],
        "bull_catalysts": [
            "Low/falling initial jobless claims, positive real wage growth, and resilient consumer spending",
            "Easing mortgage, auto, and consumer borrowing rates supporting big-ticket demand",
            "Strong same-store sales without heavy promotional discounting",
        ],
        "bear_catalysts": [
            "Rising jobless claims (CP2 stress), falling savings buffers, or surging delinquencies",
            "Sticky inflation eroding discretionary purchasing power or margin-hurting markdowns",
            "Elevated interest rates weighing on housing, autos, and consumer credit appetite",
        ],
        "rate_sensitivity": "High (Auto/housing financing rates & consumer credit card APRs)",
        "credit_sensitivity": "High (Labor market health / initial claims & household delinquency trends)",
        "margin_drivers": "Promotional discounting, wage inflation, freight/inventory turns, consumer elasticity",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Consumer Cyclical": {
        "etf": "XLY",
        "cyclicality": "Consumer Cyclical",
        "keywords": [
            "real wage growth",
            "jobless claims",
            "consumer credit",
            "same-store sales",
            "promotional discounting",
            "housing & auto rates",
            "e-commerce & travel",
            "discretionary spend",
        ],
        "bull_catalysts": [
            "Low/falling initial jobless claims, positive real wage growth, and resilient consumer spending",
            "Easing mortgage, auto, and consumer borrowing rates supporting big-ticket demand",
            "Strong same-store sales without heavy promotional discounting",
        ],
        "bear_catalysts": [
            "Rising jobless claims (CP2 stress), falling savings buffers, or surging delinquencies",
            "Sticky inflation eroding discretionary purchasing power or margin-hurting markdowns",
            "Elevated interest rates weighing on housing, autos, and consumer credit appetite",
        ],
        "rate_sensitivity": "High (Auto/housing financing rates & consumer credit card APRs)",
        "credit_sensitivity": "High (Labor market health / initial claims & household delinquency trends)",
        "margin_drivers": "Promotional discounting, wage inflation, freight/inventory turns, consumer elasticity",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Consumer Staples": {
        "etf": "XLP",
        "cyclicality": "Defensive",
        "keywords": [
            "staples & household",
            "private label vs brand",
            "input & commodity costs",
            "volume vs price mix",
            "dividend yield",
            "defensive rotation",
            "grocery & personal care",
            "trade-down effect",
        ],
        "bull_catalysts": [
            "Risk-off or cautious macro regimes driving defensive rotation and low-volatility demand",
            "Falling agricultural, packaging, or freight costs expanding gross margins",
            "Steady unit volumes and brand pricing power with minimal private-label trade-down",
        ],
        "bear_catalysts": [
            "Rising Treasury yields making dividend yields less competitive against cash/bonds",
            "Consumers trading down to cheaper store/private-label brands or volume contraction",
            "Input cost spikes that cannot be passed through without hurting unit demand",
        ],
        "rate_sensitivity": "Moderate (Bond-proxy dividend valuation competes with Treasury yields)",
        "credit_sensitivity": "Low (Inelastic household staples demand)",
        "margin_drivers": "Agricultural/packaging input costs, private-label trade-down, volume vs. price mix",
        "favored_regimes": ["cautious", "elevated", "high_stress"],
        "caution_regimes": [],
    },
    "Consumer Defensive": {
        "etf": "XLP",
        "cyclicality": "Defensive",
        "keywords": [
            "staples & household",
            "private label vs brand",
            "input & commodity costs",
            "volume vs price mix",
            "dividend yield",
            "defensive rotation",
            "grocery & personal care",
            "trade-down effect",
        ],
        "bull_catalysts": [
            "Risk-off or cautious macro regimes driving defensive rotation and low-volatility demand",
            "Falling agricultural, packaging, or freight costs expanding gross margins",
            "Steady unit volumes and brand pricing power with minimal private-label trade-down",
        ],
        "bear_catalysts": [
            "Rising Treasury yields making dividend yields less competitive against cash/bonds",
            "Consumers trading down to cheaper store/private-label brands or volume contraction",
            "Input cost spikes that cannot be passed through without hurting unit demand",
        ],
        "rate_sensitivity": "Moderate (Bond-proxy dividend valuation competes with Treasury yields)",
        "credit_sensitivity": "Low (Inelastic household staples demand)",
        "margin_drivers": "Agricultural/packaging input costs, private-label trade-down, volume vs. price mix",
        "favored_regimes": ["cautious", "elevated", "high_stress"],
        "caution_regimes": [],
    },
    "Communication Services": {
        "etf": "XLC",
        "cyclicality": "Mixed Growth / Cyclical",
        "keywords": [
            "digital ad spend",
            "streaming ARPU & churn",
            "engagement & video",
            "AI ad targeting",
            "telecom leverage",
            "subscriber net adds",
            "content amortizations",
            "media competition",
        ],
        "bull_catalysts": [
            "Strengthening digital advertising demand, ad-tier monetization, and AI targeting lift",
            "Growing streaming/platform subscribers and ARPU paired with disciplined content spend",
            "Stable yields supporting mega-cap media platforms and lower refinancing drag for telecoms",
        ],
        "bear_catalysts": [
            "Corporate marketing/ad budget pullbacks during slower growth or tighter liquidity",
            "Rising streaming churn, content cost inflation, or intense social/video competition",
            "Higher interest rates pressuring leveraged telecom balance sheets and multiples",
        ],
        "rate_sensitivity": "Moderate–High (Digital ad growth duration + telecom debt load)",
        "credit_sensitivity": "Moderate (Ad spend cyclicality; legacy telecom leverage)",
        "margin_drivers": "Digital ad CPMs, streaming ARPU/churn, AI infrastructure opex",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["high_stress"],
    },
    "Materials": {
        "etf": "XLB",
        "cyclicality": "Commodity Cyclical",
        "keywords": [
            "copper & industrial metals",
            "chemicals & specialty",
            "global PMI",
            "US dollar (DXY)",
            "construction & mining",
            "feedstock spreads",
            "china demand",
            "commodity cycle",
        ],
        "bull_catalysts": [
            "Rising global industrial activity, construction demand, or stronger Copper/Gold ratio",
            "Weaker US dollar (DXY below 20d SMA) boosting USD-denominated commodity prices",
            "Widening chemical and metals spreads with restocking across manufacturing supply chains",
        ],
        "bear_catalysts": [
            "Global manufacturing contraction or weak industrial/housing demand",
            "Firm US dollar (DXY above 20d SMA) or sluggish commodity pricing power",
            "Elevated energy/feedstock costs or excess capacity squeezing chemical/metal margins",
        ],
        "rate_sensitivity": "Moderate (USD inverse correlation & global construction rates)",
        "credit_sensitivity": "Moderate–High (Global industrial/China PMI & Copper/Gold regime)",
        "margin_drivers": "Spot metal/chemical spreads, energy feedstock costs, smelter/plant utilization",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Basic Materials": {
        "etf": "XLB",
        "cyclicality": "Commodity Cyclical",
        "keywords": [
            "copper & industrial metals",
            "chemicals & specialty",
            "global PMI",
            "US dollar (DXY)",
            "construction & mining",
            "feedstock spreads",
            "china demand",
            "commodity cycle",
        ],
        "bull_catalysts": [
            "Rising global industrial activity, construction demand, or stronger Copper/Gold ratio",
            "Weaker US dollar (DXY below 20d SMA) boosting USD-denominated commodity prices",
            "Widening chemical and metals spreads with restocking across manufacturing supply chains",
        ],
        "bear_catalysts": [
            "Global manufacturing contraction or weak industrial/housing demand",
            "Firm US dollar (DXY above 20d SMA) or sluggish commodity pricing power",
            "Elevated energy/feedstock costs or excess capacity squeezing chemical/metal margins",
        ],
        "rate_sensitivity": "Moderate (USD inverse correlation & global construction rates)",
        "credit_sensitivity": "Moderate–High (Global industrial/China PMI & Copper/Gold regime)",
        "margin_drivers": "Spot metal/chemical spreads, energy feedstock costs, smelter/plant utilization",
        "favored_regimes": ["risk_on"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Utilities": {
        "etf": "XLU",
        "cyclicality": "Defensive / Rate-Proxy",
        "keywords": [
            "10Y Treasury yield",
            "data center power load",
            "regulated ROE",
            "rate base growth",
            "grid & transmission capex",
            "dividend yield",
            "power demand",
            "defensive yield",
        ],
        "bull_catalysts": [
            "Falling 10-year Treasury yields paired with defensive equity rotation",
            "Accelerating electricity load growth from data centers, electrification, and grid upgrades",
            "Constructive rate-case outcomes and allowed return on equity (ROE) approvals",
        ],
        "bear_catalysts": [
            "Rising bond yields increasing competition from risk-free Treasuries and raising debt costs",
            "Unfavorable regulatory rate rulings or delayed cost recovery on large capex projects",
            "Sharp risk-on equity rallies rotating capital out of defensive utility names",
        ],
        "rate_sensitivity": "Very High (Regulated ROE & dividend yield vs. 10Y Treasury; power demand upside)",
        "credit_sensitivity": "Low–Moderate (High capex/debt load offset by regulated rate base)",
        "margin_drivers": "Allowed regulatory ROE, data-center power load growth, natural gas/power input costs",
        "favored_regimes": ["cautious", "elevated", "high_stress"],
        "caution_regimes": [],
    },
    "Real Estate": {
        "etf": "XLRE",
        "cyclicality": "Rate-Sensitive",
        "keywords": [
            "10Y / mortgage rates",
            "cap rates & NAV",
            "same-store NOI",
            "refinancing wall",
            "occupancy & leasing",
            "FFO / AFFO growth",
            "CMBS & credit spreads",
            "REIT dividend",
        ],
        "bull_catalysts": [
            "Declining long-term interest rates and lower refinancing costs boosting REIT valuations/NAV",
            "Steady same-store net operating income (NOI), high occupancy, and FFO/AFFO growth",
            "Tightening credit spreads and stabilizing commercial/industrial/residential property values",
        ],
        "bear_catalysts": [
            "Higher-for-longer or rising Treasury yields pressuring cap rates and debt refinancing",
            "Widening credit/CMBS spreads or softening occupancy and rental pricing power",
            "Balance-sheet leverage strain on REITs facing near-term debt maturities",
        ],
        "rate_sensitivity": "Very High (Cap rate spreads vs. 10Y Treasury & refinancing walls)",
        "credit_sensitivity": "High (CMBS / unsecured debt spreads & tenant occupancy)",
        "margin_drivers": "Same-store NOI growth, debt refinancing rates, property tax & insurance inflation",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["elevated", "high_stress"],
    },
    "Fund / Index": {
        "etf": "SPY",
        "cyclicality": "Benchmark",
        "keywords": [
            "S&P 500 breadth",
            "profit margins",
            "BAA-10Y credit",
            "jobless claims",
            "YoY earnings/price",
            "liquidity & volatility",
            "index leadership",
            "broad participation",
        ],
        "bull_catalysts": [
            "Clear Gate 1 credit/labor checks, expanding S&P margins, and broad market breadth",
            "Positive YoY momentum with constructive trend alignment across major equity indices",
            "Contained volatility and healthy liquidity supporting index inflows",
        ],
        "bear_catalysts": [
            "Gate 1 credit spread widening or rising jobless claims signaling macro stress",
            "Contracting profit margins, deteriorating breadth, or sharp volatility spikes",
            "Macro regime shift into elevated or high-stress conditions",
        ],
        "rate_sensitivity": "Broad Market (Tracks aggregate S&P 500 equity duration)",
        "credit_sensitivity": "Broad Market (Tracks aggregate investment-grade & macro liquidity)",
        "margin_drivers": "Aggregate S&P 500 operating & net profit margins",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["high_stress"],
    },
}

# Alias normalization so slightly different vendor labels map cleanly
SECTOR_ALIASES: dict[str, str] = {
    "tech": "Technology",
    "technology": "Technology",
    "information technology": "Information Technology",
    "semiconductors": "Semiconductors",
    "semis": "Semiconductors",
    "semiconductor": "Semiconductors",
    "financials": "Financials",
    "financial services": "Financial Services",
    "health care": "Health Care",
    "healthcare": "Healthcare",
    "energy": "Energy",
    "industrials": "Industrials",
    "consumer discretionary": "Consumer Discretionary",
    "consumer cyclical": "Consumer Cyclical",
    "consumer staples": "Consumer Staples",
    "consumer defensive": "Consumer Defensive",
    "communication services": "Communication Services",
    "communications": "Communication Services",
    "materials": "Materials",
    "basic materials": "Basic Materials",
    "utilities": "Utilities",
    "real estate": "Real Estate",
    "fund / index": "Fund / Index",
    "index": "Fund / Index",
}

DEFENSIVE_SECTORS = {
    "Health Care",
    "Healthcare",
    "Consumer Staples",
    "Consumer Defensive",
    "Utilities",
}

CYCLICAL_AND_RATE_SENSITIVE_SECTORS = {
    "Technology",
    "Information Technology",
    "Semiconductors",
    "Financials",
    "Financial Services",
    "Industrials",
    "Consumer Discretionary",
    "Consumer Cyclical",
    "Materials",
    "Basic Materials",
    "Real Estate",
}


def _short_tag(text: str, max_len: int = 58) -> str:
    """Return a concise summary of a sensitivity or margin driver string."""
    clean = str(text or "").strip()
    if not clean:
        return "N/A"
    primary = clean.split("(")[0].strip().rstrip(".,;")
    if len(primary) <= max_len:
        return primary
    return primary[: max_len - 1].rstrip() + "…"


def normalize_sector_name(raw_sector: Any) -> str:
    """Normalize raw sector/industry string into a canonical key."""
    if raw_sector is None:
        return "Unclassified"
    cleaned = str(raw_sector).strip()
    if not cleaned or cleaned in {"—", "-", "N/A", "None", "nan"}:
        return "Unclassified"
    return SECTOR_ALIASES.get(cleaned.lower(), cleaned)


def _is_semiconductor_holding(
    ticker: str,
    item: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> bool:
    """Detect whether a holding represents a semiconductor/foundry/memory name."""
    tkr = str(ticker or "").strip().upper()
    if tkr in KNOWN_SEMICONDUCTOR_TICKERS:
        return True
    blob_parts: list[str] = []
    for src in (item or {}, meta or {}):
        if isinstance(src, dict):
            for key in ("industry", "sub_industry", "subindustry", "theme", "sector", "company", "name"):
                val = src.get(key)
                if val is not None and str(val).strip():
                    blob_parts.append(str(val).strip().lower())
    blob = " ".join(blob_parts)
    return any(
        term in blob
        for term in ("semiconductor", "foundry", "wafer", "dram", "hbm", "nand", "fabless")
    )


def get_sector_profile(sector_name: str) -> dict[str, Any]:
    """Return registry metadata for a canonical sector name with a deterministic SPY fallback."""
    canonical = normalize_sector_name(sector_name)
    profile = SECTOR_DRIVER_REGISTRY.get(canonical)
    if profile is not None:
        return {
            "sector": canonical,
            "keywords": list(profile.get("keywords", [])),
            "bull_catalysts": list(profile.get("bull_catalysts", [])),
            "bear_catalysts": list(profile.get("bear_catalysts", [])),
            "favored_regimes": list(profile.get("favored_regimes", [])),
            "caution_regimes": list(profile.get("caution_regimes", [])),
            "etf": profile["etf"],
            "rate_sensitivity": profile["rate_sensitivity"],
            "credit_sensitivity": profile["credit_sensitivity"],
            "margin_drivers": profile["margin_drivers"],
            "cyclicality": profile["cyclicality"],
        }
    return {
        "sector": canonical,
        "etf": "SPY",
        "keywords": [
            "sector momentum",
            "earnings & margins",
            "rate & credit backdrop",
            "relative strength",
        ],
        "bull_catalysts": [
            "Positive ETF price momentum above key moving averages with supportive macro backdrop",
            "Improving earnings/margin expectations and benign credit spreads",
        ],
        "bear_catalysts": [
            "Breakdown below key moving averages or deteriorating macro/credit conditions",
            "Margin compression or negative earnings revisions",
        ],
        "rate_sensitivity": "Moderate (Benchmarked to broad S&P 500)",
        "credit_sensitivity": "Moderate (Benchmarked to broad macro credit conditions)",
        "margin_drivers": "Aggregate revenue growth, input cost pass-through & operating leverage",
        "cyclicality": "Broad Market",
        "favored_regimes": ["risk_on", "cautious"],
        "caution_regimes": ["high_stress"],
    }


def match_holding_keywords(
    sector_keywords: list[str],
    *text_fields: Any,
) -> list[str]:
    """
    Match sector keywords against holding/company/note text fields.
    Falls back to returning the top 3 sector keywords when no text override matches.
    """
    clean_kws = [str(k).strip() for k in (sector_keywords or []) if str(k).strip()]
    combined_text = " ".join(
        str(t).strip().lower() for t in text_fields if t is not None and str(t).strip()
    )
    if not combined_text:
        return clean_kws[:3]

    matched: list[str] = []
    for kw in clean_kws:
        tokens = [tok.strip().lower() for tok in kw.replace("/", " ").split() if len(tok.strip()) >= 3]
        if kw.lower() in combined_text or any(tok in combined_text for tok in tokens):
            matched.append(kw)

    return matched if matched else clean_kws[:3]


def _compute_rsi(series: pd.Series, period: int = 14) -> float | None:
    """Compute Wilder-style 14d RSI deterministically from a closing price series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < period + 1:
        return None
    delta = clean.diff().dropna()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    last_loss = float(avg_loss.iloc[-1])
    last_gain = float(avg_gain.iloc[-1])
    if last_loss == 0.0:
        return 100.0 if last_gain > 0.0 else 50.0
    rs = last_gain / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def compute_etf_trend_metrics(close_series: pd.Series, etf_ticker: str) -> dict[str, Any]:
    """Compute deterministic trend & momentum metrics from a daily close series."""
    clean = pd.to_numeric(close_series, errors="coerce").dropna()
    if clean.empty:
        return {
            "etf": etf_ticker,
            "available": False,
            "as_of": None,
            "close": None,
            "sma_20": None,
            "sma_50": None,
            "sma_200": None,
            "sma_50_rising": None,
            "pct_vs_sma20": None,
            "pct_vs_sma50": None,
            "pct_vs_sma200": None,
            "ret_20d_pct": None,
            "ret_63d_pct": None,
            "rsi_14d": None,
            "trend_score": 0,
            "trend_label": "Mixed / Consolidating",
            "baseline_state": "Mixed / Consolidating",
            "trend_direction": "neutral",
        }

    latest_close = float(clean.iloc[-1])
    as_of = (
        pd.Timestamp(clean.index[-1]).strftime("%Y-%m-%d")
        if hasattr(clean.index, "strftime")
        else str(clean.index[-1])
    )

    sma_20 = float(clean.tail(20).mean()) if len(clean) >= 20 else None
    sma_50 = float(clean.tail(50).mean()) if len(clean) >= 50 else None
    sma_200 = float(clean.tail(200).mean()) if len(clean) >= 120 else None

    sma_50_rising: bool | None = None
    if len(clean) >= 55:
        sma_50_prev = float(clean.iloc[-55:-5].mean())
        sma_50_rising = bool(sma_50 is not None and sma_50 > sma_50_prev)

    pct_vs_20 = round(((latest_close - sma_20) / sma_20) * 100.0, 2) if sma_20 else None
    pct_vs_50 = round(((latest_close - sma_50) / sma_50) * 100.0, 2) if sma_50 else None
    pct_vs_200 = round(((latest_close - sma_200) / sma_200) * 100.0, 2) if sma_200 else None

    ret_20d = (
        round(((latest_close / float(clean.iloc[-21])) - 1.0) * 100.0, 2)
        if len(clean) >= 21
        else None
    )
    ret_63d = (
        round(((latest_close / float(clean.iloc[-64])) - 1.0) * 100.0, 2)
        if len(clean) >= 64
        else None
    )
    rsi_14 = _compute_rsi(clean, period=14)

    score = 0
    if pct_vs_20 is not None:
        score += 1 if pct_vs_20 > 0 else -1
    if pct_vs_50 is not None:
        score += 1 if pct_vs_50 > 0 else -1
    if pct_vs_200 is not None:
        score += 1 if pct_vs_200 > 0 else -1
    elif ret_63d is not None:
        score += 1 if ret_63d > 0 else -1

    # Single unified trend classification across `ETF Trend` and `Baseline:`
    above_50 = isinstance(pct_vs_50, (int, float)) and pct_vs_50 > 0
    below_50 = isinstance(pct_vs_50, (int, float)) and pct_vs_50 < 0
    neg_20d = isinstance(ret_20d, (int, float)) and ret_20d < 0
    pos_20d = isinstance(ret_20d, (int, float)) and ret_20d > 0

    if (above_50 and (pos_20d or sma_50_rising is True) and score >= 1) or score >= 2:
        trend_label = "Uptrend"
        trend_direction = "upward"
    elif (below_50 and (sma_50_rising is False or neg_20d) and score <= -1) or score <= -2:
        trend_label = "Downtrend"
        trend_direction = "downward"
    else:
        trend_label = "Mixed / Consolidating"
        trend_direction = "neutral"

    return {
        "etf": etf_ticker,
        "available": True,
        "as_of": as_of,
        "close": round(latest_close, 2),
        "sma_20": round(sma_20, 2) if sma_20 is not None else None,
        "sma_50": round(sma_50, 2) if sma_50 is not None else None,
        "sma_200": round(sma_200, 2) if sma_200 is not None else None,
        "sma_50_rising": sma_50_rising,
        "pct_vs_sma20": pct_vs_20,
        "pct_vs_sma50": pct_vs_50,
        "pct_vs_sma200": pct_vs_200,
        "ret_20d_pct": ret_20d,
        "ret_63d_pct": ret_63d,
        "rsi_14d": rsi_14,
        "trend_score": score,
        "trend_label": trend_label,
        "baseline_state": trend_label,
        "trend_direction": trend_direction,
    }


def fetch_sector_etf_trends(
    etf_tickers: list[str],
    cache_path: Path | None = DEFAULT_CACHE_PATH,
    refresh: bool = False,
    max_cache_age_seconds: int = 3600,
    preloaded_closes: dict[str, pd.Series] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Fetch or load cached trend/momentum metrics for benchmark sector ETFs.
    Deterministic offline fallback: reads `Parsed_Data/sector_etf_trends.json` if network is unavailable.
    """
    unique_etfs = sorted({str(t).strip().upper() for t in etf_tickers if str(t).strip()})
    results: dict[str, dict[str, Any]] = {}

    if isinstance(preloaded_closes, dict):
        for etf in unique_etfs:
            if etf in preloaded_closes and isinstance(preloaded_closes[etf], pd.Series):
                results[etf] = compute_etf_trend_metrics(preloaded_closes[etf], etf)

    cached_map: dict[str, dict[str, Any]] = {}
    if cache_path and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_etfs = payload.get("etfs") if isinstance(payload, dict) else {}
            fetched_ts = payload.get("fetched_epoch") if isinstance(payload, dict) else None
            is_fresh = (
                not refresh
                and isinstance(fetched_ts, (int, float))
                and (datetime.now(timezone.utc).timestamp() - float(fetched_ts)) <= max_cache_age_seconds
            )
            if isinstance(cached_etfs, dict):
                cached_map = cached_etfs
                if is_fresh:
                    for etf in unique_etfs:
                        if etf not in results and etf in cached_etfs:
                            results[etf] = {
                                **compute_etf_trend_metrics(pd.Series(dtype=float), etf),
                                **cached_etfs[etf],
                            }
        except Exception:
            cached_map = {}

    missing_etfs = [e for e in unique_etfs if e not in results]

    if missing_etfs and yf is not None:
        try:
            dl = yf.download(
                missing_etfs,
                period="1y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                group_by="ticker",
            )
            if isinstance(dl, pd.DataFrame) and not dl.empty:
                for etf in missing_etfs:
                    close_s: pd.Series | None = None
                    if isinstance(dl.columns, pd.MultiIndex):
                        if etf in dl.columns.get_level_values(0) and "Close" in dl[etf].columns:
                            close_s = dl[etf]["Close"]
                    elif "Close" in dl.columns and len(missing_etfs) == 1:
                        close_s = dl["Close"]

                    if close_s is not None and not close_s.dropna().empty:
                        results[etf] = compute_etf_trend_metrics(close_s, etf)
        except Exception:
            pass

    for etf in unique_etfs:
        if etf not in results:
            if etf in cached_map and isinstance(cached_map[etf], dict):
                base = compute_etf_trend_metrics(pd.Series(dtype=float), etf)
                merged = {**base, **cached_map[etf]}
                if "trend_label" in merged and "baseline_state" not in cached_map[etf]:
                    merged["baseline_state"] = merged["trend_label"]
                results[etf] = merged
            else:
                results[etf] = compute_etf_trend_metrics(pd.Series(dtype=float), etf)

    if cache_path and results:
        try:
            merged_cache = {**cached_map, **results}
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "fetched_epoch": datetime.now(timezone.utc).timestamp(),
                "etfs": merged_cache,
            }
            cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    return results


# ---------------------------------------------------------------------------
# yfinance News Fetching & Deterministic Sentiment Layer
# ---------------------------------------------------------------------------

def _parse_yf_news_item(raw_item: Any) -> dict[str, str] | None:
    """Normalize yfinance news items across nested (`content`) and flat schemas."""
    if not isinstance(raw_item, dict):
        return None
    content = raw_item.get("content") if isinstance(raw_item.get("content"), dict) else raw_item
    title = str(content.get("title") or raw_item.get("title") or "").strip()
    summary = str(content.get("summary") or raw_item.get("summary") or "").strip()
    pub_date = str(
        content.get("pubDate")
        or content.get("displayTime")
        or raw_item.get("providerPublishTime")
        or ""
    ).strip()
    if not title and not summary:
        return None
    return {
        "title": title,
        "summary": summary,
        "pub_date": pub_date,
    }


def classify_headline_sentiment(
    headline: str,
    summary: str = "",
    bull_catalysts: list[str] | None = None,
    bear_catalysts: list[str] | None = None,
    keywords: list[str] | None = None,
) -> str:
    """Deterministic keyword/catalyst heuristic returning 'bullish', 'bearish', or 'neutral'."""
    text = f"{headline} {summary}".lower().strip()
    if not text:
        return "neutral"

    bull_terms = {
        "rally", "surge", "jump", "soar", "beat", "beats", "upgrade", "upgrades",
        "bullish", "rebound", "tailwind", "expand", "expanding", "accelerates",
        "record high", "outperform", "strong demand", "easing", "lower yields",
    }
    bear_terms = {
        "drop", "drops", "fall", "falls", "plunge", "slump", "miss", "misses",
        "downgrade", "downgrades", "bearish", "headwind", "contract", "contracting",
        "slowdown", "warning", "cut", "cuts", "layoffs", "default", "spike in yields",
    }

    for drv in (bull_catalysts or []):
        for tok in drv.lower().replace("/", " ").split():
            if len(tok) >= 5:
                bull_terms.add(tok)
    for drv in (bear_catalysts or []):
        for tok in drv.lower().replace("/", " ").split():
            if len(tok) >= 5:
                bear_terms.add(tok)

    bull_hits = sum(1 for t in bull_terms if t in text)
    bear_hits = sum(1 for t in bear_terms if t in text)

    if bull_hits > bear_hits:
        return "bullish"
    if bear_hits > bull_hits:
        return "bearish"
    return "neutral"


def fetch_etf_news_signals(
    etf_tickers: list[str],
    profiles_by_etf: dict[str, dict[str, Any]] | None = None,
    count_per_etf: int = 5,
    preloaded_news: dict[str, list[dict[str, str]]] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Fetch recent yfinance news per benchmark ETF and derive a top headline + sentiment.
    Safe when `yf` is unavailable or returns empty lists.
    """
    unique_etfs = sorted({str(t).strip().upper() for t in etf_tickers if str(t).strip()})
    output: dict[str, dict[str, Any]] = {}

    for etf in unique_etfs:
        items: list[dict[str, str]] = []
        if isinstance(preloaded_news, dict) and isinstance(preloaded_news.get(etf), list):
            for raw in preloaded_news[etf]:
                parsed = _parse_yf_news_item(raw)
                if parsed:
                    items.append(parsed)
        elif yf is not None:
            try:
                tk = yf.Ticker(etf)
                raw_news = tk.get_news(count=count_per_etf, tab="news") if hasattr(tk, "get_news") else tk.news
                if isinstance(raw_news, list):
                    for raw in raw_news[:count_per_etf]:
                        parsed = _parse_yf_news_item(raw)
                        if parsed:
                            items.append(parsed)
            except Exception:
                items = []

        prof = (profiles_by_etf or {}).get(etf, {})
        top_item = items[0] if items else {"title": "", "summary": "", "pub_date": ""}
        sentiment = classify_headline_sentiment(
            headline=top_item.get("title", ""),
            summary=top_item.get("summary", ""),
            bull_catalysts=prof.get("bull_catalysts"),
            bear_catalysts=prof.get("bear_catalysts"),
            keywords=prof.get("keywords"),
        )
        output[etf] = {
            "etf": etf,
            "headline": top_item.get("title") or None,
            "summary": top_item.get("summary") or None,
            "pub_date": top_item.get("pub_date") or None,
            "sentiment": sentiment,
            "articles": items,
        }

    return output


# ---------------------------------------------------------------------------
# Phase 3 — Part 3: Upward vs. Downward ETF Trend (Average Baseline First, Then News)
# ---------------------------------------------------------------------------

def classify_baseline_trend_average(
    etf_trend: dict[str, Any],
    spy_trend: dict[str, Any] | None = None,
    gate1_vetoed: bool = False,
) -> dict[str, Any]:
    """
    Step 1 of Part 3: Establish the aligned trend baseline from the unified
    `trend_label` (`Uptrend`, `Downtrend`, `Mixed / Consolidating`), 14d RSI stretch,
    and relative strength vs. SPY BEFORE layering news.
    """
    etf = str(etf_trend.get("etf") or "ETF")
    available = bool(etf_trend.get("available"))
    pct_50 = etf_trend.get("pct_vs_sma50")
    sma50_rising = etf_trend.get("sma_50_rising")
    ret_20d = etf_trend.get("ret_20d_pct")
    ret_63d = etf_trend.get("ret_63d_pct")
    rsi_14 = etf_trend.get("rsi_14d")

    rel_20d_vs_spy: float | None = None
    if isinstance(spy_trend, dict) and isinstance(ret_20d, (int, float)):
        spy_ret_20 = spy_trend.get("ret_20d_pct")
        if isinstance(spy_ret_20, (int, float)):
            rel_20d_vs_spy = round(float(ret_20d) - float(spy_ret_20), 2)

    rsi_stretched = isinstance(rsi_14, (int, float)) and float(rsi_14) >= 70.0
    rsi_oversold = isinstance(rsi_14, (int, float)) and float(rsi_14) <= 30.0

    if not available:
        baseline_state = "Mixed / Consolidating"
        trend_direction = "neutral"
        execution_rule = (
            f"Trend data for {etf} is unavailable; wait for price/MA structure "
            "and Gate 1 clarity before scaling risk."
        )
    else:
        unified_label = str(etf_trend.get("trend_label") or "Mixed / Consolidating")
        baseline_state = unified_label
        if unified_label == "Uptrend":
            trend_direction = "upward"
            execution_rule = (
                f"14d RSI is stretched ({rsi_14:.1f})—avoid chasing vertical spikes; "
                "favor pullbacks/retests toward rising moving averages and bases."
                if rsi_stretched
                else "Favor pullbacks/retests toward rising moving averages and bases "
                "rather than chasing vertical spikes; let winners work while relative "
                "strength vs. SPY and macro gates hold."
            )
        elif unified_label == "Downtrend":
            trend_direction = "downward"
            gate_txt = (
                "Gate 1 is active/unclear"
                if gate1_vetoed
                else "trend structure stabilizes or Gate 1 is clear"
            )
            execution_rule = (
                f"Treat bounces inside a {etf} downtrend as suspect until {gate_txt}; "
                "keep initial sizing modest and watch relative strength vs. SPY / defensives."
            )
        else:
            trend_direction = "neutral"
            execution_rule = (
                f"{etf} is in a mixed/consolidating trend across moving averages and momentum; "
                "keep sizing measured and wait for clean 50d SMA confirmation or pullback support."
            )

    metrics_bits: list[str] = []
    if isinstance(pct_50, (int, float)):
        ma_dir_txt = (
            "rising" if sma50_rising is True else ("falling" if sma50_rising is False else "flat/unk")
        )
        metrics_bits.append(f"{pct_50:+.1f}% vs {ma_dir_txt} 50d SMA")
    if isinstance(ret_20d, (int, float)):
        metrics_bits.append(f"20d {ret_20d:+.1f}%")
    if isinstance(ret_63d, (int, float)):
        metrics_bits.append(f"63d {ret_63d:+.1f}%")
    if isinstance(rsi_14, (int, float)):
        metrics_bits.append(f"RSI14 {rsi_14:.1f}")
    if isinstance(rel_20d_vs_spy, (int, float)):
        metrics_bits.append(f"vs SPY(20d) {rel_20d_vs_spy:+.2f}pp")

    detail_str = ", ".join(metrics_bits) if metrics_bits else "limited series"
    summary = f"{baseline_state} ({etf}: {detail_str}). {execution_rule}"

    return {
        "step": 1,
        "baseline_state": baseline_state,
        "trend_direction": trend_direction,
        "rsi_stretched": rsi_stretched,
        "rsi_oversold": rsi_oversold,
        "rel_20d_vs_spy_pct": rel_20d_vs_spy,
        "execution_rule": execution_rule,
        "summary": summary,
    }


def layer_news_on_trend_baseline(
    baseline: dict[str, Any],
    news_sentiment: str | None = None,
    news_headline: str | None = None,
    up_drivers: list[str] | None = None,
    down_drivers: list[str] | None = None,
) -> dict[str, Any]:
    """
    Step 2 of Part 3: Layer news sentiment & matching Up/Down Drivers on top of
    the Step 1 baseline trend average.
    """
    trend_dir = str(baseline.get("trend_direction") or "neutral").lower()
    baseline_state = str(baseline.get("baseline_state") or "Mixed / Consolidating")
    rsi_stretched = bool(baseline.get("rsi_stretched"))

    raw_sent = str(news_sentiment or "").strip().lower()
    if raw_sent in {"bullish", "bull", "positive", "up", "tailwind"}:
        sentiment = "bullish"
    elif raw_sent in {"bearish", "bear", "negative", "down", "headwind"}:
        sentiment = "bearish"
    elif raw_sent in {"neutral", "mixed", "flat"}:
        sentiment = "neutral"
    else:
        sentiment = "none"

    up_list = [str(d).strip() for d in (up_drivers or []) if str(d).strip()]
    down_list = [str(d).strip() for d in (down_drivers or []) if str(d).strip()]
    headline_clean = str(news_headline or "").strip()
    search_blob = f"{headline_clean} {' '.join(up_list)} {' '.join(down_list)}".lower()

    matched_drivers: list[str] = []
    if headline_clean:
        candidates_pool = (
            up_list
            if sentiment == "bullish"
            else (down_list if sentiment == "bearish" else up_list + down_list)
        )
        for drv in candidates_pool:
            tokens = [
                tok.lower() for tok in drv.replace("/", " ").replace("-", " ").split() if len(tok) >= 4
            ]
            if any(tok in headline_clean.lower() for tok in tokens):
                matched_drivers.append(drv)
    if not matched_drivers:
        if sentiment == "bullish" and up_list:
            matched_drivers = up_list[:2]
        elif sentiment == "bearish" and down_list:
            matched_drivers = down_list[:2]

    if trend_dir == "upward":
        if sentiment == "bullish":
            overlay_code = "continuation_confirmed"
            overlay_label = "Bullish News + Uptrend -> Confirms Continuation"
            action_guidance = (
                "Confirms continuation: stay aligned with the upward trend, "
                "favor pullbacks toward rising moving averages rather than chasing spikes, "
                "and let winners work while relative strength vs. SPY and macro gates hold."
            )
        elif sentiment == "bearish":
            overlay_code = "trim_or_tighten_stops"
            stretch_qualifier = (
                " Price/RSI is stretched, making near-term profit-taking or trimming even more timely."
                if rsi_stretched
                else ""
            )
            overlay_label = "Bearish News + Uptrend -> Signals Trimming or Tightening Stops"
            action_guidance = (
                "Signals trimming exposure or tightening stops: bearish catalysts are "
                f"hitting an established uptrend.{stretch_qualifier}"
            )
        else:
            overlay_code = "baseline_upward_no_conflicting_news"
            overlay_label = "Uptrend Baseline (No Bearish Catalyst Override)"
            action_guidance = str(
                baseline.get("execution_rule")
                or "Favor pullbacks toward rising moving averages and let winners work."
            )
    elif trend_dir == "downward":
        if sentiment == "bearish":
            overlay_code = "caution_downside_reinforced"
            overlay_label = "Bearish News + Downtrend -> Reinforces Caution / Downside Risk"
            action_guidance = (
                "Reinforces caution / downside risk: bearish news aligns with a downward "
                "trend baseline; keep initial sizing modest and avoid catching falling knives."
            )
        elif sentiment == "bullish":
            overlay_code = "relief_bounce_until_reclaim"
            overlay_label = "Bullish News + Downtrend -> Relief / Mean-Reversion Bounce Only"
            action_guidance = (
                "Treat first reaction as a relief / mean-reversion bounce until price "
                "reclaims key trend levels (e.g., 50d SMA / prior structure) and keeps sizing modest."
            )
        else:
            overlay_code = "baseline_downward_caution"
            overlay_label = "Downtrend Baseline (Treat Bounces as Suspect)"
            action_guidance = str(
                baseline.get("execution_rule")
                or "Treat bounces inside a downtrend as suspect until trend structure stabilizes."
            )
    else:
        overlay_code = "mixed_baseline_await_confirmation"
        overlay_label = f"{baseline_state} ({sentiment.capitalize() if sentiment != 'none' else 'No News'})"
        action_guidance = str(
            baseline.get("execution_rule")
            or "Wait for trend structure and macro gates to confirm direction before sizing up."
        )

    driver_note = (
        f" Matched drivers: {'; '.join(matched_drivers)}."
        if matched_drivers
        else (" Headline context: " + headline_clean + "." if headline_clean else "")
    )
    combined_note = (
        f"Step 1 ({baseline_state}) -> Step 2 ({overlay_label}): {action_guidance}{driver_note}"
    )

    return {
        "step": 2,
        "news_sentiment": sentiment,
        "news_headline": headline_clean or None,
        "matched_drivers": matched_drivers,
        "overlay_code": overlay_code,
        "overlay_label": overlay_label,
        "action_guidance": action_guidance,
        "combined_note": combined_note,
        "has_driver_text_match": bool(search_blob.strip() and matched_drivers),
    }


def apply_part3_trend_then_news(
    etf_trend: dict[str, Any],
    spy_trend: dict[str, Any] | None = None,
    gate1_vetoed: bool = False,
    news_sentiment: str | None = None,
    news_headline: str | None = None,
    up_drivers: list[str] | None = None,
    down_drivers: list[str] | None = None,
) -> dict[str, Any]:
    """Run Step 1 (baseline trend average first) then Step 2 (news layer second)."""
    step1 = classify_baseline_trend_average(
        etf_trend=etf_trend,
        spy_trend=spy_trend,
        gate1_vetoed=gate1_vetoed,
    )
    step2 = layer_news_on_trend_baseline(
        baseline=step1,
        news_sentiment=news_sentiment,
        news_headline=news_headline,
        up_drivers=up_drivers,
        down_drivers=down_drivers,
    )
    return {
        "step1_baseline": step1,
        "step2_news_layer": step2,
        "baseline_state": step1["baseline_state"],
        "trend_direction": step1["trend_direction"],
        "overlay_code": step2["overlay_code"],
        "overlay_label": step2["overlay_label"],
        "action_guidance": step2["action_guidance"],
        "combined_note": step2["combined_note"],
    }


# ---------------------------------------------------------------------------
# Phase 3 — Macro + Sector Trend Blending (`sector_stance` & `industry_note`)
# ---------------------------------------------------------------------------

def _extract_macro_inputs(macro_context: dict[str, Any] | None) -> dict[str, Any]:
    """Safely extract regime, Gate 1 veto, profit margin direction, and breadth RSI from `macro_context`."""
    ctx = macro_context if isinstance(macro_context, dict) else {}
    regime = str(ctx.get("active_regime") or "risk_on").strip().lower()

    veto_block = ctx.get("gate1_veto") if isinstance(ctx.get("gate1_veto"), dict) else {}
    vetoed = bool(veto_block.get("vetoed", False))
    cp1 = veto_block.get("cp1_baa_spread") if isinstance(veto_block.get("cp1_baa_spread"), dict) else {}
    cp2 = veto_block.get("cp2_jobless_claims") if isinstance(veto_block.get("cp2_jobless_claims"), dict) else {}
    cp1_red = str(cp1.get("status", "")).upper() == "RED"
    cp2_red = str(cp2.get("status", "")).upper() == "RED"

    margins = ctx.get("profit_margins") if isinstance(ctx.get("profit_margins"), dict) else {}
    margin_val = margins.get("latest_value")
    margin_qoq = margins.get("qoq_change_pp") or margins.get("delta_pp")
    margin_dir = str(margins.get("direction") or "").lower()
    if not margin_dir:
        if isinstance(margin_qoq, (int, float)):
            if margin_qoq > 0.15:
                margin_dir = "expanding"
            elif margin_qoq < -0.15:
                margin_dir = "contracting"
            else:
                margin_dir = "stable"
        else:
            margin_dir = "stable"

    breadth = ctx.get("breadth_rsi") if isinstance(ctx.get("breadth_rsi"), dict) else {}
    avg_rsi = breadth.get("avg_rsi")
    if avg_rsi is None:
        horizons = breadth.get("by_horizon") if isinstance(breadth.get("by_horizon"), dict) else {}
        vals = [float(v) for v in horizons.values() if isinstance(v, (int, float))]
        avg_rsi = round(sum(vals) / len(vals), 2) if vals else None

    return {
        "regime": regime,
        "vetoed": vetoed,
        "cp1_red": cp1_red,
        "cp2_red": cp2_red,
        "margin_val": margin_val,
        "margin_qoq": margin_qoq,
        "margin_dir": margin_dir,
        "avg_breadth_rsi": avg_rsi,
    }


def _build_regime_transmission_note(
    canonical: str,
    etf: str,
    stance: str,
    macro_inputs: dict[str, Any],
) -> str:
    """Explain how active Gate 1 / macro conditions transmit to this sector ETF."""
    regime = macro_inputs["regime"]
    vetoed = macro_inputs["vetoed"]
    cp1_red = macro_inputs["cp1_red"]
    cp2_red = macro_inputs["cp2_red"]
    margin_dir = macro_inputs["margin_dir"]

    notes: list[str] = []
    if vetoed or cp1_red or cp2_red:
        reasons = []
        if cp1_red:
            reasons.append("BAA-10Y credit stress")
        if cp2_red:
            reasons.append("rising jobless claims")
        reason_str = " & ".join(reasons) if reasons else "Gate 1 veto"
        if canonical in DEFENSIVE_SECTORS:
            notes.append(f"{etf} may see defensive/yield demand amid {reason_str}")
        else:
            notes.append(f"{reason_str.capitalize()} pressures {etf} risk appetite/financing")
    elif regime == "risk_on":
        notes.append(f"{regime.upper()} backdrop supports {etf} when trend & breadth hold")
    elif regime in {"cautious", "elevated"}:
        notes.append(f"{regime.upper()} regime favors selectivity and risk control on {etf}")
    elif regime == "high_stress":
        notes.append(f"HIGH_STRESS regime calls for strict sizing discipline on {etf}")

    if margin_dir == "expanding":
        notes.append("expanding S&P margins aid operating leverage")
    elif margin_dir == "contracting":
        notes.append("contracting S&P margins test earnings durability")

    if stance == "Headwind":
        notes.append("keep position sizing conservative until trend & macro align")
    elif stance == "Tailwind":
        notes.append("favorable setup; watch for overbought extensions")

    return "; ".join(notes).capitalize() + "." if notes else f"Stance: {stance}."


def evaluate_sector_stance(
    sector_name: str,
    profile: dict[str, Any],
    etf_trend: dict[str, Any],
    macro_inputs: dict[str, Any],
    spy_trend: dict[str, Any] | None = None,
    news_sentiment: str | None = None,
    news_headline: str | None = None,
) -> dict[str, Any]:
    """
    Deterministically blend macro_context (regime, profit margin direction, breadth RSI)
    with benchmark sector ETF trend/momentum and Part 3 (baseline first, then news)
    to produce `sector_stance`, `industry_note`, `keywords`, `bull_catalysts`,
    `bear_catalysts`, and `part3_trend_news`.
    """
    canonical = profile["sector"]
    etf = profile["etf"]
    regime = macro_inputs["regime"]
    vetoed = macro_inputs["vetoed"]
    margin_dir = macro_inputs["margin_dir"]
    avg_rsi = macro_inputs["avg_breadth_rsi"]
    trend_score = int(etf_trend.get("trend_score") or 0)
    trend_label = str(etf_trend.get("trend_label") or "Mixed / Consolidating")
    pct_20 = etf_trend.get("pct_vs_sma20")
    pct_50 = etf_trend.get("pct_vs_sma50")
    pct_200 = etf_trend.get("pct_vs_sma200")
    ret_20d = etf_trend.get("ret_20d_pct")

    composite_score = 0

    # 1. Sector ETF price trend & momentum (-2 to +2)
    if trend_score >= 2:
        composite_score += 2
    elif trend_score == 1:
        composite_score += 1
    elif trend_score == -1:
        composite_score -= 1
    elif trend_score <= -2:
        composite_score -= 2

    # 2. Sharp negative momentum / multi-MA breakdown penalty (-1 to -2)
    is_defensive = canonical in DEFENSIVE_SECTORS
    is_cyclical = canonical in CYCLICAL_AND_RATE_SENSITIVE_SECTORS

    below_all_mas = (
        isinstance(pct_20, (int, float))
        and pct_20 < 0
        and isinstance(pct_50, (int, float))
        and pct_50 < 0
        and isinstance(pct_200, (int, float))
        and pct_200 < 0
    )
    sharp_20d_drop = isinstance(ret_20d, (int, float)) and float(ret_20d) <= -8.0

    if not is_defensive and (
        sharp_20d_drop
        or (below_all_mas and isinstance(ret_20d, (int, float)) and ret_20d < -3.0)
    ):
        composite_score -= (
            2 if (sharp_20d_drop and isinstance(pct_50, (int, float)) and pct_50 < -3.0) else 1
        )

    # 3. Macro Regime & Gate 1 Veto alignment (-2 to +1)
    if vetoed or regime in {"high_stress", "elevated"}:
        if is_defensive:
            composite_score += 1
        elif is_cyclical:
            composite_score -= 2
        else:
            composite_score -= 1
    elif regime == "cautious":
        if is_cyclical and trend_score <= 0:
            composite_score -= 1
    elif regime == "risk_on":
        if is_cyclical and trend_score >= 1:
            composite_score += 1

    # 4. Corporate Profit Margin direction (-1 to +1)
    if margin_dir == "expanding":
        composite_score += 1
    elif margin_dir == "contracting":
        composite_score -= 1

    # 5. Multi-timeframe Breadth RSI confirmation (-1 to +1)
    if isinstance(avg_rsi, (int, float)):
        if avg_rsi >= 55.0:
            composite_score += 1
        elif avg_rsi <= 42.0:
            composite_score -= 1

    if composite_score >= 2:
        stance = "Tailwind"
    elif composite_score <= -2:
        stance = "Headwind"
    else:
        stance = "Neutral"

    keywords = list(profile.get("keywords") or [])
    bull_catalysts = list(profile.get("bull_catalysts") or [])
    bear_catalysts = list(profile.get("bear_catalysts") or [])
    primary_up = bull_catalysts[0] if bull_catalysts else "positive macro & trend alignment"
    primary_down = bear_catalysts[0] if bear_catalysts else "trend breakdown or macro stress"
    regime_note = _build_regime_transmission_note(canonical, etf, stance, macro_inputs)

    part3 = apply_part3_trend_then_news(
        etf_trend=etf_trend,
        spy_trend=spy_trend,
        gate1_vetoed=vetoed,
        news_sentiment=news_sentiment,
        news_headline=news_headline,
        up_drivers=bull_catalysts,
        down_drivers=bear_catalysts,
    )

    trend_bits: list[str] = [f"{etf} {trend_label.lower()}"]
    if isinstance(pct_50, (int, float)):
        trend_bits.append(f"{pct_50:+.1f}% vs 50d SMA")
    if isinstance(ret_20d, (int, float)):
        trend_bits.append(f"{ret_20d:+.1f}% 20d")
    trend_phrase = ", ".join(trend_bits)

    macro_phrase = f"{regime.upper()} regime"
    if vetoed:
        macro_phrase += " (Gate 1 veto active)"
    if margin_dir != "stable":
        macro_phrase += f", {margin_dir} S&P margins"
    if isinstance(avg_rsi, (int, float)):
        macro_phrase += f", breadth RSI {avg_rsi:.1f}"

    kw_preview = ", ".join(keywords[:4])
    sens_tag = (
        f"Rates: {_short_tag(profile['rate_sensitivity'], 42)} | "
        f"Credit: {_short_tag(profile['credit_sensitivity'], 42)} | "
        f"Margins: {_short_tag(profile['margin_drivers'], 46)}"
    )
    industry_note = (
        f"{stance}: {trend_phrase} under {macro_phrase} | "
        f"Baseline: {part3['baseline_state']} | "
        f"{sens_tag} | "
        f"Keywords: [{kw_preview}] | Up if: {primary_up} | Down if: {primary_down}"
    )

    return {
        "sector": canonical,
        "etf_proxy": etf,
        "sector_stance": stance,
        "composite_score": composite_score,
        "keywords": keywords,
        "keywords_str": ", ".join(keywords),
        "bull_catalysts": bull_catalysts,
        "bear_catalysts": bear_catalysts,
        "primary_bull_driver": primary_up,
        "primary_bear_driver": primary_down,
        "regime_transmission_note": regime_note,
        "baseline_state": part3["baseline_state"],
        "trend_direction": part3["trend_direction"],
        "part3_trend_news": part3,
        "industry_note": industry_note,
        "rate_sensitivity": profile["rate_sensitivity"],
        "credit_sensitivity": profile["credit_sensitivity"],
        "margin_drivers": profile["margin_drivers"],
        "cyclicality": profile["cyclicality"],
        "etf_trend": etf_trend,
    }


def extract_sectors_from_top10(
    top10_filtered: dict[str, Any] | None = None,
    raw_data: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """
    Collect every sector present in the filtered `etf_top10` holdings mapped to its tickers.
    Splits `Semiconductors` (`SOXX`) out when semiconductor sub-industry/theme metadata is
    present on holdings so chip names can be tracked separately from `Technology` (`XLK`).
    """
    sector_tickers: dict[str, list[str]] = {}
    stock_meta = (
        top10_filtered.get("stock_metadata")
        if isinstance(top10_filtered, dict) and isinstance(top10_filtered.get("stock_metadata"), dict)
        else {}
    )
    holdings = (
        top10_filtered.get("holdings")
        if isinstance(top10_filtered, dict) and isinstance(top10_filtered.get("holdings"), list)
        else []
    )

    fallback_map = {
        "00939": "Financial Services",
        "01398": "Financial Services",
        "VRTPX": "Fund / Index",
    }

    has_explicit_semi_metadata = False
    for item in holdings:
        if not isinstance(item, dict):
            continue
        tkr = str(item.get("ticker") or "").strip().upper()
        meta = stock_meta.get(tkr) if isinstance(stock_meta.get(tkr), dict) else {}
        raw_sub = " ".join(
            str(src.get(k) or "").lower()
            for src in (item, meta)
            if isinstance(src, dict)
            for k in ("industry", "sub_industry", "subindustry", "theme")
        )
        if "semiconductor" in raw_sub or "foundry" in raw_sub or "memory" in raw_sub:
            has_explicit_semi_metadata = True
            break

    for item in holdings:
        if not isinstance(item, dict):
            continue
        tkr = str(item.get("ticker") or "").strip().upper()
        if not tkr:
            continue
        meta = stock_meta.get(tkr) if isinstance(stock_meta.get(tkr), dict) else {}
        raw_sec = item.get("sector") or meta.get("sector") or fallback_map.get(tkr)
        canonical_sec = normalize_sector_name(raw_sec)
        if has_explicit_semi_metadata and _is_semiconductor_holding(tkr, item, meta):
            canonical_sec = "Semiconductors"
        bucket = sector_tickers.setdefault(canonical_sec, [])
        if tkr not in bucket:
            bucket.append(tkr)

    if not sector_tickers and isinstance(raw_data, dict):
        payload = raw_data.get("etf_top10_payload") or raw_data.get("etf_top10")
        rows = payload.get("rows") if isinstance(payload, dict) else None
        if isinstance(rows, list):
            for r in rows:
                if not isinstance(r, dict):
                    continue
                tkr = str(r.get("ticker") or r.get("Ticker") or "").strip().upper()
                if not tkr:
                    continue
                raw_sec = r.get("sector") or r.get("Sector") or fallback_map.get(tkr)
                canonical_sec = normalize_sector_name(raw_sec)
                bucket = sector_tickers.setdefault(canonical_sec, [])
                if tkr not in bucket:
                    bucket.append(tkr)

    return sector_tickers


def _extract_holding_text_hints(top10_filtered: dict[str, Any] | None) -> dict[str, str]:
    """Extract optional company/theme/interpretation text hints per ticker from `top10_filtered`."""
    hints: dict[str, str] = {}
    if not isinstance(top10_filtered, dict):
        return hints

    stock_meta = (
        top10_filtered.get("stock_metadata")
        if isinstance(top10_filtered, dict) and isinstance(top10_filtered.get("stock_metadata"), dict)
        else {}
    )
    for tkr, meta in stock_meta.items():
        if isinstance(meta, dict):
            parts = [
                str(meta.get(k)).strip()
                for k in ("company", "name", "industry", "theme", "description", "note")
                if meta.get(k) is not None and str(meta.get(k)).strip()
            ]
            if parts:
                hints[str(tkr).strip().upper()] = " ".join(parts)

    holdings = top10_filtered.get("holdings") if isinstance(top10_filtered.get("holdings"), list) else []
    for item in holdings:
        if isinstance(item, dict):
            tkr = str(item.get("ticker") or "").strip().upper()
            if not tkr:
                continue
            parts = [
                str(item.get(k)).strip()
                for k in ("company", "industry", "theme", "interpretation", "note")
                if item.get(k) is not None and str(item.get(k)).strip()
            ]
            if parts:
                existing = hints.get(tkr, "")
                hints[tkr] = f"{existing} {' '.join(parts)}".strip()

    return hints


def build_phase3_sector_overlay(
    macro_context: dict[str, Any] | None = None,
    top10_filtered: dict[str, Any] | None = None,
    raw_data: dict[str, Any] | None = None,
    cache_path: Path | None = DEFAULT_CACHE_PATH,
    refresh: bool = False,
    preloaded_closes: dict[str, pd.Series] | None = None,
    preloaded_news: dict[str, list[dict[str, str]]] | None = None,
    news_by_sector: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Main Phase 3 entry point.
    Returns an artifact containing:
      - `by_sector`: mapping keyed by canonical sector with `sector_stance`, `keywords`,
        `bull_catalysts`, `bear_catalysts`, `part3_trend_news`, and `industry_note`
      - `by_ticker`: direct lookup keyed by ticker for enriching `etf_top10` holdings
      - `stance_counts`: counts of Tailwind / Neutral / Headwind sectors
    """
    sector_tickers = extract_sectors_from_top10(top10_filtered=top10_filtered, raw_data=raw_data)
    if not sector_tickers:
        sector_tickers = {"Fund / Index": ["SPY"]}

    holding_hints = _extract_holding_text_hints(top10_filtered)
    profiles = {sec: get_sector_profile(sec) for sec in sector_tickers}
    needed_etfs = sorted({prof["etf"] for prof in profiles.values()} | {"SPY"})

    etf_trends = fetch_sector_etf_trends(
        etf_tickers=needed_etfs,
        cache_path=cache_path,
        refresh=refresh,
        preloaded_closes=preloaded_closes,
    )
    profiles_by_etf = {prof["etf"]: prof for prof in profiles.values()}
    etf_news = fetch_etf_news_signals(
        etf_tickers=needed_etfs,
        profiles_by_etf=profiles_by_etf,
        preloaded_news=preloaded_news,
    )

    spy_trend = etf_trends.get("SPY")
    macro_inputs = _extract_macro_inputs(macro_context)
    override_news_map = news_by_sector if isinstance(news_by_sector, dict) else {}

    by_sector: dict[str, dict[str, Any]] = {}
    by_ticker: dict[str, dict[str, Any]] = {}
    stance_counts = {"Tailwind": 0, "Neutral": 0, "Headwind": 0}

    for sec in sorted(sector_tickers.keys()):
        prof = profiles[sec]
        etf_sym = prof["etf"]
        trend = etf_trends.get(etf_sym) or compute_etf_trend_metrics(pd.Series(dtype=float), etf_sym)
        sec_override = override_news_map.get(sec) or override_news_map.get(etf_sym) or {}
        fetched_news = etf_news.get(etf_sym) or {}

        resolved_sentiment = (
            sec_override.get("sentiment")
            if isinstance(sec_override, dict) and sec_override.get("sentiment")
            else fetched_news.get("sentiment")
        )
        resolved_headline = (
            sec_override.get("headline")
            if isinstance(sec_override, dict) and sec_override.get("headline")
            else fetched_news.get("headline")
        )

        assessment = evaluate_sector_stance(
            sector_name=sec,
            profile=prof,
            etf_trend=trend,
            macro_inputs=macro_inputs,
            spy_trend=spy_trend,
            news_sentiment=resolved_sentiment,
            news_headline=resolved_headline,
        )
        assessment["news"] = fetched_news
        assessment["tickers"] = sector_tickers[sec]
        assessment["holding_count"] = len(sector_tickers[sec])
        by_sector[sec] = assessment

        stance = assessment["sector_stance"]
        stance_counts[stance] = stance_counts.get(stance, 0) + 1

        for tkr in sector_tickers[sec]:
            matched_kws = match_holding_keywords(
                assessment["keywords"],
                tkr,
                sec,
                holding_hints.get(tkr, ""),
            )
            by_ticker[tkr] = {
                "ticker": tkr,
                "sector": sec,
                "etf_proxy": etf_sym,
                "sector_stance": stance,
                "baseline_state": assessment["baseline_state"],
                "part3_trend_news": assessment["part3_trend_news"],
                "keywords": matched_kws,
                "keywords_str": ", ".join(matched_kws),
                "bull_catalysts": assessment["bull_catalysts"],
                "bear_catalysts": assessment["bear_catalysts"],
                "primary_bull_driver": assessment["primary_bull_driver"],
                "primary_bear_driver": assessment["primary_bear_driver"],
                "regime_transmission_note": assessment["regime_transmission_note"],
                "industry_note": assessment["industry_note"],
                "rate_sensitivity": assessment["rate_sensitivity"],
                "credit_sensitivity": assessment["credit_sensitivity"],
                "margin_drivers": assessment["margin_drivers"],
            }

    return {
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "macro_regime": macro_inputs["regime"],
        "gate1_vetoed": macro_inputs["vetoed"],
        "sector_count": len(by_sector),
        "stance_counts": stance_counts,
        "by_sector": by_sector,
        "by_ticker": by_ticker,
    }


def to_sector_overlay_dataframe(overlay: dict[str, Any]) -> pd.DataFrame:
    """Convert `build_phase3_sector_overlay` output into an export-ready DataFrame."""
    by_sector = overlay.get("by_sector") if isinstance(overlay, dict) else {}
    if not isinstance(by_sector, dict) or not by_sector:
        return pd.DataFrame(
            columns=[
                "Sector",
                "Proxy ETF",
                "Sector Stance",
                "ETF Trend",
                "% vs 50d SMA",
                "20d Ret (%)",
                "RSI 14d",
                "Rate Sensitivity",
                "Credit Sensitivity",
                "Margin Drivers",
                "Holdings",
                "Tickers",
                "Industry Note",
            ]
        )

    rows: list[dict[str, Any]] = []
    for sec in sorted(by_sector.keys()):
        info = by_sector[sec]
        trend = info.get("etf_trend") if isinstance(info.get("etf_trend"), dict) else {}
        tickers = info.get("tickers") if isinstance(info.get("tickers"), list) else []
        rows.append(
            {
                "Sector": info.get("sector", sec),
                "Proxy ETF": info.get("etf_proxy"),
                "Sector Stance": info.get("sector_stance"),
                "ETF Trend": trend.get("trend_label"),
                "% vs 50d SMA": trend.get("pct_vs_sma50"),
                "20d Ret (%)": trend.get("ret_20d_pct"),
                "RSI 14d": trend.get("rsi_14d"),
                "Rate Sensitivity": info.get("rate_sensitivity"),
                "Credit Sensitivity": info.get("credit_sensitivity"),
                "Margin Drivers": info.get("margin_drivers"),
                "Holdings": info.get("holding_count", len(tickers)),
                "Tickers": ", ".join(tickers[:8]) + ("..." if len(tickers) > 8 else ""),
                "Industry Note": info.get("industry_note"),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Offline deterministic smoke test using synthetic price series & preloaded news
    dates = pd.date_range("2025-11-01", periods=220, freq="B")
    mock_closes = {
        "SPY": pd.Series(np.linspace(550, 585, len(dates)), index=dates),
        "XLK": pd.Series(np.linspace(200, 245, len(dates)), index=dates),
        "XLF": pd.Series(np.linspace(48, 41, len(dates)), index=dates),
        "XLV": pd.Series(np.linspace(140, 144, len(dates)), index=dates),
    }
    mock_news = {
        "XLK": [{"title": "Hyperscaler AI capex & cloud spend accelerate", "summary": "Strong demand"}],
        "XLF": [{"title": "Bank bounce on rate cut chatter", "summary": "Relief rally"}],
    }
    mock_macro = {
        "active_regime": "cautious",
        "gate1_veto": {"vetoed": False},
        "profit_margins": {"latest_value": 12.4, "qoq_change_pp": 0.25},
        "breadth_rsi": {"avg_rsi": 56.2},
    }
    mock_top10 = {
        "holdings": [
            {"ticker": "AAPL", "sector": "Technology", "company": "Apple Inc."},
            {"ticker": "00939", "sector": "Financial Services"},
            {"ticker": "UNH", "sector": "Health Care", "company": "UnitedHealth Group"},
        ]
    }
    artifact = build_phase3_sector_overlay(
        macro_context=mock_macro,
        top10_filtered=mock_top10,
        cache_path=None,
        preloaded_closes=mock_closes,
        preloaded_news=mock_news,
    )
    print(json.dumps(artifact, indent=2))