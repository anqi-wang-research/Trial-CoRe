from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
from typing import Any, Iterable

from trialcore.evaluation.metrics import (
    compute_average_path_length,
    compute_human_review_rate,
    compute_invalid_transition_rate,
    compute_stop_reason_distribution,
)


def _blocked_reasons(row: dict[str, Any]) -> dict[str, Any]:
    reasons = row.get("blocked_next_action_reasons")
    if isinstance(reasons, dict):
        return reasons
    decision = row.get("guard_decision")
    if isinstance(decision, dict) and isinstance(decision.get("reasons"), dict):
        return decision["reasons"]
    return {}


def evaluate_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compute workflow metrics from trajectory JSONL rows.

    Ranking metrics are intentionally outside this function and remain the
    responsibility of the shared module evaluator.
    """

    materialized = [row for row in rows if isinstance(row, dict)]
    step_rows = [row for row in materialized if not row.get("final")]
    final_rows = [row for row in materialized if row.get("final")]

    steps_by_patient: dict[str, list[int]] = defaultdict(list)
    blocked_action_count = 0
    guard_trigger_count = 0
    observed_guard_rules: Counter[str] = Counter()

    for row in step_rows:
        patient_id = str(row.get("patient_id", ""))
        step = row.get("step")
        if patient_id and isinstance(step, int):
            steps_by_patient[patient_id].append(step)

        reasons = _blocked_reasons(row)
        blocked_action_count += len(reasons)
        if reasons or row.get("guard_action") == "blocked":
            guard_trigger_count += 1

        rule_ids = row.get("guard_rule_ids")
        if isinstance(rule_ids, dict):
            observed_guard_rules.update(str(value) for value in rule_ids.values())

    planning_steps = [max(values) for values in steps_by_patient.values() if values]
    patients_with_errors = len(
        {
            str(row.get("patient_id", ""))
            for row in final_rows
            if row.get("errors")
        }
    )

    return {
        "rows": len(materialized),
        "step_rows": len(step_rows),
        "final_rows": len(final_rows),
        "patients": len(
            {
                str(row.get("patient_id", ""))
                for row in materialized
                if row.get("patient_id") is not None
            }
        ),
        "average_planning_steps": mean(planning_steps) if planning_steps else 0.0,
        "guard_trigger_rate": (
            guard_trigger_count / len(step_rows) if step_rows else 0.0
        ),
        "guard_trigger_count": guard_trigger_count,
        "blocked_action_count": blocked_action_count,
        "patients_with_errors": patients_with_errors,
        "observed_guard_rule_counts": dict(sorted(observed_guard_rules.items())),
        "invalid_transition_rate": compute_invalid_transition_rate(materialized),
        "human_review_rate": compute_human_review_rate(materialized),
        "average_path_length": compute_average_path_length(final_rows),
        "stop_reason_distribution": compute_stop_reason_distribution(final_rows),
    }
