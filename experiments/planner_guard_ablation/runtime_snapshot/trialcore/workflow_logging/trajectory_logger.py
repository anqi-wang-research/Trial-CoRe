from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from ..utils.io_utils import append_jsonl


class TrajectoryLogger:
    def __init__(self, output_path: str | None, truncate: bool = False) -> None:
        self.output_path = Path(output_path) if output_path else None
        if self.output_path:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            if truncate:
                self.output_path.write_text("", encoding="utf-8")
            else:
                self.output_path.touch(exist_ok=True)
        self._steps: dict[str, int] = {}

    def _to_dict(self, value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        return value

    def log_step(self, patient_id: str, state: dict, selected_action: str, guard_decision: Any | None = None) -> None:
        if not self.output_path:
            return
        decision_payload = self._to_dict(guard_decision) if guard_decision else None
        step = self._steps.get(patient_id, 0) + 1
        self._steps[patient_id] = step
        append_jsonl(self.output_path, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "patient_id": patient_id,
            "current_action": state.get("current_action"),
            "candidate_next_actions": state.get("candidate_next_actions", []),
            "valid_next_actions": state.get("valid_next_actions", []),
            "selected_next_action": selected_action,
            "selected_next_action_source": state.get("selected_next_action_source"),
            "planner_policy": state.get("planner_policy"),
            "blocked_next_action_reasons": state.get("blocked_next_action_reasons", {}),
            "guard_rule_ids": state.get("guard_rule_ids", {}),
            "guard_action": "blocked" if state.get("blocked_next_action_reasons") else "allow",
            "action_path": state.get("action_path", []),
            "current_step": state.get("current_step"),
            "critical_fields_missing": state.get("critical_fields_missing", []),
            "retrieved_trial_count": state.get("retrieved_trial_count", 0),
            "hard_exclusion_flag": state.get("hard_exclusion_flag", False),
            "evidence_conflict_flag": state.get("evidence_conflict_flag", False),
            "ranking_confidence": state.get("ranking_confidence", 0.0),
            "guard_decision": decision_payload,
        })

    def log_final(self, patient_id: str, state: dict) -> None:
        if not self.output_path:
            return
        append_jsonl(self.output_path, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "patient_id": patient_id,
            "final": True,
            "stop_reason": state.get("stop_reason"),
            "action_path": state.get("action_path", []),
            "warnings": state.get("warnings", []),
            "errors": state.get("errors", []),
        })
