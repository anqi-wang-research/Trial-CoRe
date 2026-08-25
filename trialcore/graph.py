from __future__ import annotations

from langgraph.graph import END, StateGraph

from trialcore.planner.action_enums import ActionName, StopReason
from trialcore.planner.router import PlannerRouter
from trialcore.services.aggregation_service import (
    aggregate_for_patient,
    summarize_aggregation_result,
)
from trialcore.services.keyword_service import (
    generate_keywords_for_patient,
    summarize_keyword_result,
)
from trialcore.services.matching_service import (
    match_trials_for_patient,
    summarize_matching_result,
)
from trialcore.services.ranking_service import (
    rank_trials_for_patient,
    summarize_ranking_result,
)
from trialcore.services.retrieval_service import summarize_retrieval_result
from trialcore.state import PatientWorkflowState
from trialcore.utils.logging_utils import log_step
from trialcore.utils.state_utils import append_action, append_log, is_backtrack


VALID_MODES = {"baseline", "planner"}


def _normalize_mode(mode: str) -> str:
    normalized = (mode or "baseline").strip().lower()
    if normalized == "knowagent_rule":
        normalized = "planner"
    if normalized not in VALID_MODES:
        raise ValueError(f"Unsupported mode: {mode}")
    return normalized


def _build_final_output(state: PatientWorkflowState, mode: str) -> dict:
    return {
        "patient_id": state.get("patient_id", "unknown"),
        "mode": state.get("mode", mode),
        "keyword_summary": state.get("keyword_summary", ""),
        "keyword_conditions": state.get("keyword_conditions", []),
        "hard_missing_fields": state.get("hard_missing_fields", []),
        "soft_missing_fields": state.get("soft_missing_fields", []),
        "critical_fields_missing": state.get("critical_fields_missing", []),
        "retrieved_trial_ids": state.get("retrieved_trial_ids", []),      # full eval list
        "candidate_trial_ids": state.get("candidate_trial_ids", []),      # shortlist for downstream
        "retrieved_trial_count": state.get("retrieved_trial_count", 0),
        "retrieved_trial_count_eval": state.get("retrieved_trial_count_eval", 0),
        "retrieval_scores": state.get("retrieval_scores", {}),
        "matching_results": state.get("matching_results", {}),
        "two_stage_verified_trial_ids": state.get("two_stage_verified_trial_ids", []),
        "aggregation_results": state.get("aggregation_results", {}),
        "ranked_results": state.get("ranked_results", []),
        "warnings": state.get("warnings", []),
        "errors": state.get("errors", []),
        "action_path": state.get("action_path", []),
        "stop_reason": state.get("stop_reason"),
    }


def _clear_downstream_from_keyword(state: PatientWorkflowState) -> dict:
    return {
        "retrieved_trial_ids": [],
        "candidate_trial_ids": [],
        "retrieved_trials": [],
        "retrieval_scores": {},
        "missing_info_request_emitted": False,
        "retrieved_trial_count": 0,
        "retrieved_trial_count_eval": 0,
        "retrieval_confidence": 0.0,
        "coverage_score": 0.0,
        "needs_query_rewrite": False,
        **_clear_downstream_from_retrieval(state),
    }


def _clear_downstream_from_retrieval(state: PatientWorkflowState) -> dict:
    return {
        "matching_results": {},
        "matching_confidence": 0.0,
        "unknown_criteria_count": 0,
        "hard_exclusion_flag": False,
        "evidence_conflict_flag": False,
        "criterion_trajectory_count": 0,
        "invalid_path_count": 0,
        "fallback_count": 0,
        "path_legality_rate": 0.0,
        "weak_trajectory_ratio": 0.0,
        **_clear_downstream_from_matching(state),
    }


def _clear_downstream_from_matching(state: PatientWorkflowState) -> dict:
    return {
        "aggregation_results": {},
        "final_recommendation_ready": False,
        "trace_complete": False,
        "output_schema_valid": False,
        **_clear_downstream_from_aggregation(state),
    }


def _clear_downstream_from_aggregation(state: PatientWorkflowState) -> dict:
    return {
        "ranked_results": [],
        "ranking_confidence": 0.0,
        "score_margin": 0.0,
        "rerank_needed": False,
    }


def build_graph(retrieval_service, mode: str = "baseline", router: PlannerRouter | None = None, trajectory_logger=None):
    mode = _normalize_mode(mode)
    graph = StateGraph(PatientWorkflowState)
    router = router or PlannerRouter(max_retry=2)

    def keyword_node(state: PatientWorkflowState):
        log_step("workflow", "enter keyword node", True)
        try:
            result = generate_keywords_for_patient(
                patient_text=state["patient_text"],
                model_name=state["keyword_model"],
                verbose=True,
            )
            summary = summarize_keyword_result(result, state["patient_text"])
            
            # Merge errors from service result if any
            all_errors = list(state.get("errors", []))
            if "errors" in summary:
                all_errors.extend(summary.pop("errors"))
                
            return {
                **_clear_downstream_from_keyword(state),
                **summary,
                "errors": all_errors,
                "mode": mode,
                "current_step": "keyword_done",
                "current_action": ActionName.KEYWORD.value,
                "action_path": append_action(state, ActionName.KEYWORD.value),
                "logs": append_log(state, "keyword done"),
                "service_results": {**state.get("service_results", {}), "keyword": summary},
            }
        except Exception as e:
            error_msg = f"Keyword generation failed: {str(e)}"
            return {
                **_clear_downstream_from_keyword(state),
                "errors": state.get("errors", []) + [error_msg],
                "logs": append_log(state, f"error: {error_msg}"),
                "current_action": ActionName.KEYWORD.value,
                "current_step": "keyword_failed",
            }

    def retrieval_node(state: PatientWorkflowState):
        log_step("workflow", "enter retrieval node", True)
        try:
            result = retrieval_service.retrieve_for_patient(
                conditions=state.get("keyword_conditions", []),
                top_n=state["top_n"],
                eval_top_n=state.get("retrieval_eval_top_n", 500),
                k=state["retrieval_k"],
                bm25_wt=state["bm25_wt"],
                medcpt_wt=state["medcpt_wt"],
            )
            summary = summarize_retrieval_result(
                result,
                top_n=state["top_n"],
                eval_top_n=state.get("retrieval_eval_top_n", 500),
            )
            return {
                **_clear_downstream_from_retrieval(state),
                **summary,
                "current_step": "retrieval_done",
                "current_action": ActionName.RETRIEVAL.value,
                "action_path": append_action(state, ActionName.RETRIEVAL.value),
                "logs": append_log(state, "retrieval done"),
                "service_results": {**state.get("service_results", {}), "retrieval": summary},
            }
        except Exception as e:
            error_msg = f"Retrieval failed: {str(e)}"
            return {
                **_clear_downstream_from_retrieval(state),
                "errors": state.get("errors", []) + [error_msg],
                "logs": append_log(state, f"error: {error_msg}"),
                "current_action": ActionName.RETRIEVAL.value,
                "current_step": "retrieval_failed",
            }

    def matching_node(state: PatientWorkflowState):
        log_step("workflow", "enter matching node", True)
        if not state.get("retrieved_trials"):
            return {
                **_clear_downstream_from_matching(state),
                "current_step": "matching_skipped",
                "current_action": ActionName.MATCHING.value,
                "action_path": append_action(state, ActionName.MATCHING.value),
                "logs": append_log(state, "matching skipped due to empty retrieval results"),
            }
        try:
            result = match_trials_for_patient(
                patient_text=state["patient_text"],
                candidate_trials=state.get("retrieved_trials", []),
                model_name=state["matching_model"],
                verbose=True,
                patient_id=state.get("patient_id", "unknown"),
                retrieval_scores=state.get("retrieval_scores", {}),
                verification_top_k=state.get("verification_top_k", 10),
            )
            summary = summarize_matching_result(result)
            verified_ids = [
                trial_id
                for trial_id, item in result.items()
                if isinstance(item, dict)
                and isinstance(item.get("_meta"), dict)
                and item["_meta"].get("stage") == "criterion_verified"
            ]
            return {
                **_clear_downstream_from_matching(state),
                **summary,
                "two_stage_verified_trial_ids": verified_ids,
                "current_step": "matching_done",
                "current_action": ActionName.MATCHING.value,
                "action_path": append_action(state, ActionName.MATCHING.value),
                "logs": append_log(state, "matching done"),
                "service_results": {**state.get("service_results", {}), "matching": summary},
            }
        except Exception as e:
            error_msg = f"Matching failed: {str(e)}"
            return {
                **_clear_downstream_from_matching(state),
                "errors": state.get("errors", []) + [error_msg],
                "logs": append_log(state, f"error: {error_msg}"),
                "current_action": ActionName.MATCHING.value,
                "current_step": "matching_failed",
            }

    def aggregation_node(state: PatientWorkflowState):
        log_step("workflow", "enter aggregation node", True)
        if not state.get("matching_results"):
             return {
                **_clear_downstream_from_aggregation(state),
                "current_step": "aggregation_skipped",
                "current_action": ActionName.AGGREGATION.value,
                "action_path": append_action(state, ActionName.AGGREGATION.value),
                "logs": append_log(state, "aggregation skipped due to empty matching results"),
            }
        try:
            aggregation_matching_results = state.get("matching_results", {})
            verified_ids = set(state.get("two_stage_verified_trial_ids", []))
            if verified_ids:
                aggregation_matching_results = {
                    trial_id: item
                    for trial_id, item in aggregation_matching_results.items()
                    if trial_id in verified_ids
                }
            result = aggregate_for_patient(
                patient_text=state["patient_text"],
                matching_results=aggregation_matching_results,
                retrieved_trials=state.get("retrieved_trials", []),
                model_name=state["aggregation_model"],
                verbose=True,
            )
            summary = summarize_aggregation_result(result)
            return {
                **_clear_downstream_from_aggregation(state),
                **summary,
                "current_step": "aggregation_done",
                "current_action": ActionName.AGGREGATION.value,
                "action_path": append_action(state, ActionName.AGGREGATION.value),
                "logs": append_log(state, "aggregation done"),
                "service_results": {**state.get("service_results", {}), "aggregation": summary},
            }
        except Exception as e:
            error_msg = f"Aggregation failed: {str(e)}"
            return {
                **_clear_downstream_from_aggregation(state),
                "errors": state.get("errors", []) + [error_msg],
                "logs": append_log(state, f"error: {error_msg}"),
                "current_action": ActionName.AGGREGATION.value,
                "current_step": "aggregation_failed",
            }

    def ranking_node(state: PatientWorkflowState):
        log_step("workflow", "enter ranking node", True)
        if (
            not state.get("matching_results")
            and not state.get("aggregation_results")
            and not state.get("candidate_trial_ids")
            and not state.get("retrieval_scores")
        ):
             return {
                "current_step": "ranking_skipped",
                "current_action": ActionName.RANKING.value,
                "action_path": append_action(state, ActionName.RANKING.value),
                "ranked_results": [],
                "ranking_confidence": 0.0,
                "score_margin": 0.0,
                "rerank_needed": False,
                "logs": append_log(state, "ranking skipped due to empty upstream results"),
            }
        try:
            result = rank_trials_for_patient(
                matching_results=state.get("matching_results", {}),
                aggregation_results=state.get("aggregation_results", {}),
                retrieval_scores=state.get("retrieval_scores", {}),
                candidate_trial_ids=state.get("candidate_trial_ids", []),
                verbose=True,
            )
            summary = summarize_ranking_result(result)
            return {
                **summary,
                "current_step": "ranking_done",
                "current_action": ActionName.RANKING.value,
                "action_path": append_action(state, ActionName.RANKING.value),
                "logs": append_log(state, "ranking done"),
                "service_results": {**state.get("service_results", {}), "ranking": summary},
            }
        except Exception as e:
            error_msg = f"Ranking failed: {str(e)}"
            return {
                "ranked_results": [],
                "ranking_confidence": 0.0,
                "score_margin": 0.0,
                "rerank_needed": False,
                "errors": state.get("errors", []) + [error_msg],
                "logs": append_log(state, f"error: {error_msg}"),
                "current_action": ActionName.RANKING.value,
                "current_step": "ranking_failed",
            }

    def report_node(state: PatientWorkflowState):
        log_step("workflow", "enter report node", True)
        next_state = {
            "current_step": "report_done",
            "current_action": ActionName.REPORT.value,
            "action_path": append_action(state, ActionName.REPORT.value),
        }
        if state.get("stop_reason") is None:
            if state.get("ranked_results"):
                next_state["stop_reason"] = StopReason.SUCCESS.value
            elif state.get("missing_info_request_emitted") or state.get("hard_missing_fields"):
                next_state["stop_reason"] = StopReason.MISSING_INFO.value
            elif state.get("retrieved_trial_count", 0) <= 0:
                next_state["stop_reason"] = StopReason.NO_CANDIDATE.value
            elif state.get("human_review_required"):
                next_state["stop_reason"] = StopReason.HUMAN_REVIEW.value
            elif state.get("errors"):
                next_state["stop_reason"] = StopReason.ERROR.value
        merged_state = {**state, **next_state}
        next_state["final_output"] = _build_final_output(merged_state, mode)
        next_state["final_recommendation_ready"] = bool(merged_state.get("ranked_results"))
        next_state["trace_complete"] = True
        next_state["output_schema_valid"] = True
        return next_state

    def ask_missing_info_node(state: PatientWorkflowState):
        hard_missing = list(state.get("hard_missing_fields", []))
        soft_missing = list(state.get("soft_missing_fields", []))
        detail = []
        if hard_missing:
            detail.append(f"hard={hard_missing}")
        if soft_missing:
            detail.append(f"soft={soft_missing}")
        warning_msg = "Critical fields missing."
        if detail:
            warning_msg = f"{warning_msg} " + " ".join(detail)
        return {
            "current_step": "ask_missing_info",
            "current_action": ActionName.ASK_MISSING_INFO.value,
            "action_path": append_action(state, ActionName.ASK_MISSING_INFO.value),
            "missing_info_request_emitted": True,
            "warnings": state.get("warnings", []) + [warning_msg],
        }

    def human_review_node(state: PatientWorkflowState):
        warnings = state.get("warnings", []) + ["Escalated to human review."]
        next_state = {
            "current_step": "human_review",
            "current_action": ActionName.HUMAN_REVIEW.value,
            "action_path": append_action(state, ActionName.HUMAN_REVIEW.value),
            "human_review_required": True,
            "stop_reason": StopReason.HUMAN_REVIEW.value,
            "warnings": warnings,
        }
        merged_state = {**state, **next_state}
        next_state["final_output"] = _build_final_output(merged_state, mode)
        next_state["trace_complete"] = True
        next_state["output_schema_valid"] = True
        return next_state

    def stop_node(state: PatientWorkflowState):
        log_step("workflow", "enter stop node", True)
        next_state = {
            "current_step": "stop",
            "current_action": ActionName.STOP.value,
            "action_path": append_action(state, ActionName.STOP.value),
            "stop_reason": state.get("stop_reason", StopReason.MAX_RETRY.value),
        }
        merged_state = {**state, **next_state}
        next_state["final_output"] = _build_final_output(merged_state, mode)
        next_state["trace_complete"] = True
        next_state["output_schema_valid"] = True
        return next_state

    def router_node(state: PatientWorkflowState):
        decision = router.select_next_action(state)
        next_action = decision.selected_action
        retry_count = state.get("retry_count", 0) + (
            1 if is_backtrack(state.get("current_action", ""), next_action) else 0
        )
        update = {
            "candidate_next_actions": decision.candidate_actions,
            "valid_next_actions": decision.valid_actions,
            "selected_next_action": next_action,
            "selected_next_action_source": decision.source,
            "blocked_next_action_reasons": decision.blocked_reasons,
            "planner_policy": getattr(router, "policy", state.get("planner_policy", "rule")),
            "retry_count": retry_count,
        }
        if trajectory_logger is not None:
            trajectory_logger.log_step(state.get("patient_id", "unknown"), {**state, **update}, next_action, decision)
        return update

    def route_next_action(state: PatientWorkflowState):
        return state.get("selected_next_action", ActionName.STOP.value)

    graph.add_node("keyword", keyword_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("matching", matching_node)
    graph.add_node("aggregation", aggregation_node)
    graph.add_node("ranking", ranking_node)
    graph.add_node("report", report_node)

    if mode == "baseline":
        graph.set_entry_point("keyword")
        graph.add_edge("keyword", "retrieval")
        graph.add_edge("retrieval", "matching")
        graph.add_edge("matching", "aggregation")
        graph.add_edge("aggregation", "ranking")
        graph.add_edge("ranking", "report")
        graph.add_edge("report", END)
        return graph.compile()

    graph.add_node("router", router_node)
    graph.add_node("ask_missing_info", ask_missing_info_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("stop_node", stop_node)
    graph.set_entry_point("keyword")
    graph.add_edge("keyword", "router")
    graph.add_edge("retrieval", "router")
    graph.add_edge("matching", "router")
    graph.add_edge("aggregation", "router")
    graph.add_edge("ranking", "router")
    graph.add_edge("report", END)
    graph.add_edge("ask_missing_info", "report")
    graph.add_edge("human_review", END)
    graph.add_edge("stop_node", END)
    graph.add_conditional_edges(
        "router",
        route_next_action,
        {
            "keyword": "keyword",
            "retrieval": "retrieval",
            "matching": "matching",
            "aggregation": "aggregation",
            "ranking": "ranking",
            "report": "report",
            "ask_missing_info": "ask_missing_info",
            "human_review": "human_review",
            "stop": "stop_node",
        },
    )
    return graph.compile()


def build_workflow_graph(retrieval_service, mode: str = "planner", trajectory_logger=None):
    return build_graph(retrieval_service=retrieval_service, mode=mode, trajectory_logger=trajectory_logger)
