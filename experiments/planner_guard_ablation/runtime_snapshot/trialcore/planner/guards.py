from __future__ import annotations

from dataclasses import dataclass, field

from .action_enums import ActionName


@dataclass
class GuardDecision:
    valid_actions: list[str]
    blocked_actions: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    rule_ids: dict[str, str] = field(default_factory=dict)


def _block(
    actions: list[str],
    action_name: str,
    reason: str,
    rule_id: str,
    reasons: dict[str, str],
    rule_ids: dict[str, str],
) -> list[str]:
    if action_name in actions:
        actions = [a for a in actions if a != action_name]
        reasons[action_name] = reason
        rule_ids[action_name] = rule_id
    return actions


def apply_guard_rules(state: dict, candidate_actions: list[str], max_retry: int = 2) -> GuardDecision:
    actions = list(candidate_actions)
    reasons: dict[str, str] = {}
    rule_ids: dict[str, str] = {}

    if state.get("hard_missing_fields"):
        actions = _block(actions, ActionName.MATCHING.value, "Critical fields missing.", "G001", reasons, rule_ids)
        actions = _block(actions, ActionName.AGGREGATION.value, "Critical fields missing.", "G001", reasons, rule_ids)
        actions = _block(actions, ActionName.RANKING.value, "Critical fields missing.", "G001", reasons, rule_ids)

    if state.get("retrieved_trial_count", 0) <= 0:
        # When retrieval returns nothing, keep REPORT available so the workflow
        # can emit a no-results report.
        actions = _block(actions, ActionName.MATCHING.value, "No retrieved trials.", "G002", reasons, rule_ids)
        actions = _block(actions, ActionName.AGGREGATION.value, "No retrieved trials.", "G002", reasons, rule_ids)
        actions = _block(actions, ActionName.RANKING.value, "No retrieved trials.", "G002", reasons, rule_ids)

    if not state.get("matching_results"):
        actions = _block(actions, ActionName.AGGREGATION.value, "No matching results.", "G003", reasons, rule_ids)
    if not state.get("aggregation_results"):
        actions = _block(actions, ActionName.RANKING.value, "No aggregation results.", "G004", reasons, rule_ids)
        # Keep REPORT and STOP available so the workflow can terminate.

    # Matching-stage conflicts are tracked in state, but do not block downstream services.
    # Let the workflow finish aggregation/ranking/report, and surface the conflict for later review.

    if state.get("retry_count", 0) >= max_retry:
        actions = _block(actions, ActionName.KEYWORD.value, f"Retry limit reached ({max_retry}).", "G005", reasons, rule_ids)
        actions = _block(actions, ActionName.RETRIEVAL.value, f"Retry limit reached ({max_retry}).", "G005", reasons, rule_ids)
        actions = _block(actions, ActionName.MATCHING.value, f"Retry limit reached ({max_retry}).", "G005", reasons, rule_ids)

    blocked = [a for a in candidate_actions if a not in actions]
    return GuardDecision(valid_actions=actions, blocked_actions=blocked, reasons=reasons, rule_ids=rule_ids)
