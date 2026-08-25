from __future__ import annotations

from typing import Any


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def compute_score_margin(ranked_results: list[dict[str, Any]]) -> float:
    if len(ranked_results) < 2:
        return safe_float(ranked_results[0].get("score", 0.0), 0.0) if ranked_results else 0.0
    return safe_float(ranked_results[0].get("score", 0.0), 0.0) - safe_float(ranked_results[1].get("score", 0.0), 0.0)


def infer_keyword_quality(conditions: list[str]) -> float:
    n = len(conditions or [])
    if n == 0:
        return 0.0
    if n < 5:
        return 0.5
    if n < 12:
        return 0.75
    return 0.9


def infer_retrieval_confidence(retrieved_trial_count: int, top_n: int) -> float:
    if top_n <= 0:
        return 0.0
    return round(min(retrieved_trial_count / max(1, min(top_n, 50)), 1.0), 4)
