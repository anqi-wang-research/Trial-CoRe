from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class PatientWorkflowState(TypedDict, total=False):
    # Inputs
    patient_id: str
    patient_text: str
    corpus: str

    # Configuration
    keyword_model: str
    matching_model: str
    aggregation_model: str
    retrieval_k: int
    bm25_wt: int
    medcpt_wt: int
    top_n: int
    verification_top_k: int
    mode: str
    max_retry: int

    # keyword generation
    keyword_summary: str
    keyword_conditions: List[str]
    keyword_raw_output: Any
    keyword_quality: float
    query_ready: bool
    hard_missing_fields: List[str]
    soft_missing_fields: List[str]
    critical_fields_missing: List[str]
    missing_info_request_emitted: bool

    # retrieval
    retrieved_trial_ids: List[str]
    candidate_trial_ids: List[str]
    retrieved_trials: List[Dict[str, Any]]
    retrieval_scores: Dict[str, float]
    retrieved_trial_count: int
    retrieved_trial_count_eval: int
    retrieval_confidence: float
    coverage_score: float
    needs_query_rewrite: bool

    # matching
    matching_results: Dict[str, Any]
    matching_confidence: float
    unknown_criteria_count: int
    hard_exclusion_flag: bool
    evidence_conflict_flag: bool
    criterion_trajectory_count: int
    invalid_path_count: int
    fallback_count: int
    path_legality_rate: float
    weak_trajectory_ratio: float
    two_stage_verified_trial_ids: List[str]

    # aggregation
    aggregation_results: Dict[str, Any]
    final_recommendation_ready: bool
    trace_complete: bool
    output_schema_valid: bool
    human_review_required: bool

    # ranking
    ranked_results: List[Dict[str, Any]]
    ranking_confidence: float
    score_margin: float
    rerank_needed: bool

    # Runtime monitoring
    current_step: str
    current_action: str
    valid_next_actions: List[str]
    selected_next_action: str
    action_path: List[str]
    retry_count: int
    stop_reason: str
    logs: List[str]
    warnings: List[str]
    errors: List[str]
    service_results: Dict[str, Any]
    trajectory_log: List[Dict[str, Any]]

    # Final outputs
    final_output: Dict[str, Any]
