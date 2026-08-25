from __future__ import annotations

from typing import Any


def _format_action_descriptions(valid_actions: list[str], action_kb: dict[str, Any]) -> list[str]:
    lines = []
    for action in valid_actions:
        definition = action_kb.get(action)
        description = getattr(definition, "description", "") if definition is not None else ""
        if description:
            lines.append(f"- {action}: {description}")
        else:
            lines.append(f"- {action}")
    return lines


def build_planner_prompt(state: dict[str, Any], valid_actions: list[str], action_kb: dict[str, Any]) -> str:
    patient_text = str(state.get("patient_text", "")).strip().replace("\n", " ")
    patient_text = patient_text[:1200]
    keyword_conditions = state.get("keyword_conditions", [])
    logs = state.get("logs", [])[-5:]
    action_lines = _format_action_descriptions(valid_actions, action_kb)

    return "\n".join([
        "You are a workflow planner for patient-trial matching.",
        "Select exactly one next action from the candidate actions.",
        "Prefer actions that keep the workflow moving when the current outputs are already usable.",
        "Do not invent new actions.",
        "Candidate actions:",
        *action_lines,
        f"current_action={state.get('current_action')}",
        f"current_step={state.get('current_step')}",
        f"critical_fields_missing={state.get('critical_fields_missing', [])}",
        f"query_ready={state.get('query_ready', False)}",
        f"keyword_quality={state.get('keyword_quality', 0.0)}",
        f"keyword_conditions={keyword_conditions}",
        f"retrieved_trial_count={state.get('retrieved_trial_count', 0)}",
        f"retrieval_confidence={state.get('retrieval_confidence', 0.0)}",
        f"coverage_score={state.get('coverage_score', 0.0)}",
        f"matching_confidence={state.get('matching_confidence', 0.0)}",
        f"unknown_criteria_count={state.get('unknown_criteria_count', 0)}",
        f"hard_exclusion_flag={state.get('hard_exclusion_flag', False)}",
        f"evidence_conflict_flag={state.get('evidence_conflict_flag', False)}",
        f"ranking_confidence={state.get('ranking_confidence', 0.0)}",
        f"retry_count={state.get('retry_count', 0)}",
        f"recent_logs={logs}",
        f"patient_text={patient_text}",
        "Return only the action name.",
    ])
