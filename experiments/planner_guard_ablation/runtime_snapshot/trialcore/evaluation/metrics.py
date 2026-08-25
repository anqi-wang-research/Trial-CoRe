from __future__ import annotations

from collections import Counter
from typing import Any


def compute_invalid_transition_rate(rows: list[dict[str, Any]]) -> float:
    blocked = 0
    total = 0
    for row in rows:
        gd = row.get("guard_decision") or {}
        total += 1
        if gd.get("blocked_actions"):
            blocked += 1
    return blocked / total if total else 0.0


def compute_human_review_rate(rows: list[dict[str, Any]]) -> float:
    total = 0
    hits = 0
    for row in rows:
        if row.get("final"):
            continue
        total += 1
        if row.get("selected_next_action") == "human_review":
            hits += 1
    return hits / total if total else 0.0


def compute_average_path_length(final_rows: list[dict[str, Any]]) -> float:
    lens = [len(r.get("action_path", [])) for r in final_rows if r.get("final")]
    return sum(lens) / len(lens) if lens else 0.0


def compute_stop_reason_distribution(final_rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(r.get("stop_reason", "unknown") for r in final_rows if r.get("final")))
