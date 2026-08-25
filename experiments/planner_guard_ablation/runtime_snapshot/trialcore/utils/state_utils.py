from __future__ import annotations

from typing import Any

from ..state import PatientWorkflowState


_ACTION_RANK = {
    "keyword": 0,
    "retrieval": 1,
    "matching": 2,
    "aggregation": 3,
    "ranking": 4,
    "report": 5,
    "ask_missing_info": 5,
    "human_review": 5,
    "stop": 6,
}


def make_initial_state(case: dict[str, Any]) -> PatientWorkflowState:
    return PatientWorkflowState(
        patient_id=str(case.get("patient_id", case.get("id", "unknown"))),
        patient_text=case.get("patient_text", ""),
        corpus=case.get("corpus", ""),
        keyword_model=case.get("keyword_model", ""),
        matching_model=case.get("matching_model", ""),
        aggregation_model=case.get("aggregation_model", ""),
        retrieval_k=int(case.get("retrieval_k", 20)),
        bm25_wt=int(case.get("bm25_wt", 1)),
        medcpt_wt=int(case.get("medcpt_wt", 1)),
        top_n=int(case.get("top_n", 2000)),
        mode=case.get("mode", "baseline"),
        max_retry=int(case.get("max_retry", 2)),
        logs=[], warnings=[], errors=[], action_path=[], valid_next_actions=[], trajectory_log=[], service_results={},
        current_step="init", current_action="keyword", retry_count=0,
    )


def append_action(state: PatientWorkflowState, action: str) -> list[str]:
    path = list(state.get("action_path", []))
    if not path or path[-1] != action:
        path.append(action)
    return path


def append_log(state: PatientWorkflowState, message: str) -> list[str]:
    return list(state.get("logs", [])) + [message]


def is_backtrack(current_action: str, next_action: str) -> bool:
    return _ACTION_RANK.get(next_action, 0) <= _ACTION_RANK.get(current_action, 0) and next_action not in {"stop", "human_review", "ask_missing_info"}
