"""
logic/scoring.py — Quantitative scoring, checkpoint weights, and regime aggregation.
"""

from __future__ import annotations

from datetime import datetime
import pandas as pd

import config
from Code_Modules.Logic.signals import status_to_score_state


def _estimate_breadth_streak_days(raw_data: dict, current_status: str) -> int:
    """Estimate consecutive days breadth_rsi has remained in its current signal band."""
    breadth_payload = raw_data.get("breadth_rsi") or raw_data.get("breadth_rsi_200d")
    history = breadth_payload.get("history") if isinstance(breadth_payload, dict) else None
    if not isinstance(history, list) or len(history) < 2:
        return 1

    def _band_status(rsi_val: float) -> str:
        if rsi_val < config.BREADTH_RSI_BUY:
            return "green"
        if rsi_val > config.BREADTH_RSI_REDUCE:
            return "red"
        return "yellow"

    streak = 0
    for item in reversed(history):
        if not isinstance(item, dict) or "rsi" not in item:
            break
        try:
            val = float(item["rsi"])
        except (ValueError, TypeError):
            break
        if _band_status(val) == current_status:
            streak += 1
        else:
            break

    return max(1, streak)


def _estimate_vix6m_streak_days(raw_data: dict, current_status: str) -> int:
    """Estimate consecutive days VIX6M has remained in its current signal band."""
    vix6m_payload = raw_data.get("vix6m")
    obs = vix6m_payload.get("observations") if isinstance(vix6m_payload, dict) else None
    if not isinstance(obs, list) or len(obs) < 2:
        return 1

    high_thresh = config.STRESS_THRESHOLDS.get("vix6m_high", 30)

    def _vix_status(raw_val: float) -> str:
        level = raw_val * 100 if raw_val < 25 else raw_val
        if level > high_thresh:
            return "red"
        if level < 20:
            return "green"
        return "yellow"

    streak = 0
    for item in reversed(obs):
        if not isinstance(item, dict):
            break
        raw_v = item.get("value", item.get("close"))
        try:
            val = float(raw_v)
        except (ValueError, TypeError):
            break
        if _vix_status(val) == current_status:
            streak += 1
        else:
            break

    return max(1, streak)


def _is_extreme(ind_id: str, value) -> bool:
    """Flag extreme readings for checkpoints that support extreme weighting."""
    if value is None:
        return False
    try:
        num = float(value)
        if pd.isna(num):
            return False
    except (ValueError, TypeError):
        return False

    if ind_id == "cp6":
        return num < 15.0 or num > 90.0
    if ind_id == "cp9":
        level = num * 100 if num < 25 else num
        return level > 35.0
    return False


def calculate_regime_scores(raw_data: dict, indicator_statuses: dict) -> dict:
    """
    Compute individual checkpoint scores (CP5 through CP10), check for recent
    confluence clusters, and return aggregate scores and position sizing.
    """
    raw_dict = raw_data if isinstance(raw_data, dict) else {}
    statuses = indicator_statuses if isinstance(indicator_statuses, dict) else {}

    cp_scores: dict[str, float] = {}
    cp_details: dict[str, dict] = {}

    for ind_id in config.GATE2_IDS:
        ind_info = statuses.get(ind_id, {})
        status = str(ind_info.get("status", "yellow")).lower()
        state_str = status_to_score_state(status)

        if ind_id == "cp6":
            days = _estimate_breadth_streak_days(raw_dict, status)
        elif ind_id == "cp9":
            days = _estimate_vix6m_streak_days(raw_dict, status)
        else:
            days = 1

        extreme = _is_extreme(ind_id, ind_info.get("value"))
        score_val = config.score_cp(state=state_str, days=days, extreme=extreme)

        cp_scores[ind_id] = score_val
        cp_details[ind_id] = {
            "state": state_str,
            "days": days,
            "extreme": extreme,
            "score": score_val,
        }

    gate2_items = [
        statuses[k] for k in config.GATE2_IDS if isinstance(statuses.get(k), dict)
    ]
    red_count = sum(1 for item in gate2_items if item.get("status") == "red")
    green_count = sum(1 for item in gate2_items if item.get("status") == "green")

    confluence_bull = green_count >= 4
    confluence_bear = red_count >= 3

    raw_score = sum(cp_scores.values())
    if confluence_bull:
        raw_score += config.CONFLUENCE_BONUS
    elif confluence_bear:
        raw_score -= config.CONFLUENCE_BONUS

    size_pct = config.compute_size(raw_score)

    return {
        "checkpoint_scores": cp_scores,
        "checkpoint_details": cp_details,
        "raw_score": round(raw_score, 2),
        "size": size_pct,
        "size_pct": size_pct,
        "confluence_bull": confluence_bull,
        "confluence_bear": confluence_bear,
        "computed_at": datetime.now().isoformat(),
    }