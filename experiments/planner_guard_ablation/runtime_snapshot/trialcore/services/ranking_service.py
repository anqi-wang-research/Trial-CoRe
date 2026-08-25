from __future__ import annotations

import math

from trialcore.utils.logging_utils import log_step
from trialcore.utils.result_utils import compute_score_margin, safe_float

eps = 1e-9


def _criterion_triplet_to_score(criterion_type: str, triplet: list) -> tuple[float, float]:
    if not isinstance(triplet, list) or len(triplet) < 3:
        return 0.0, 0.0
    evidence_ids = triplet[1] if isinstance(triplet[1], list) else []
    label = str(triplet[2]).strip().lower()
    base_conf = 0.7 if evidence_ids else 0.4
    if label == "not enough information":
        return 0.0, 0.0
    if criterion_type == "inclusion":
        if label == "included":
            return base_conf, base_conf
        if label == "not included":
            return -base_conf, base_conf
    if criterion_type == "exclusion":
        if label == "excluded":
            return -base_conf, base_conf
        if label == "not excluded":
            return base_conf, base_conf
    return 0.0, 0.0


def get_matching_score(matching):
    """Preserve the reference ranking score calculation."""
    if not isinstance(matching, dict):
        return 0.0

    # Trial mode fallback
    if "match" in matching:
        match_value = str(matching.get("match", "")).strip().lower()
        conf = safe_float(matching.get("confidence", 0.0), 0.0)
        if conf > 1: conf /= 100.0
        conf = max(0.0, min(conf, 1.0))
        if match_value in ["yes", "y", "true", "1"]: return conf
        if match_value in ["no", "n", "false", "0"]: return -1.0
        return 0.0

    # Criterion mode (punitive logic)
    included = 0
    not_inc = 0
    no_info_inc = 0
    excluded = 0
    not_exc = 0
    no_info_exc = 0

    inclusion = matching.get("inclusion", {})
    if isinstance(inclusion, dict):
        for triplet in inclusion.values():
            if not isinstance(triplet, list) or len(triplet) < 3: continue
            label = str(triplet[2]).strip().lower()
            if label == "included": included += 1
            elif label == "not included": not_inc += 1
            elif label == "not enough information": no_info_inc += 1

    exclusion = matching.get("exclusion", {})
    if isinstance(exclusion, dict):
        for triplet in exclusion.values():
            if not isinstance(triplet, list) or len(triplet) < 3: continue
            label = str(triplet[2]).strip().lower()
            if label == "excluded": excluded += 1
            elif label == "not excluded": not_exc += 1
            elif label == "not enough information": no_info_exc += 1

    score = 0.0
    # Baseline3 formula: included / (total_valid_inclusion) - 1 (if any fail)
    denom = included + not_inc + no_info_inc
    if denom > 0:
        score += included / denom
    
    if not_inc > 0:
        score -= 1.0
    
    if excluded > 0:
        score -= 1.0
        
    return score



def get_agg_score(assessment):
    if not isinstance(assessment, dict):
        return 0.0

    try:
        rel_score = float(assessment["relevance_score_R"])
        eli_score = float(assessment["eligibility_score_E"])
        if not math.isfinite(rel_score) or not math.isfinite(eli_score):
            return 0.0
        rel_score = min(100.0, max(0.0, rel_score))
        eli_score = min(rel_score, max(-rel_score, eli_score))
    except Exception:
        rel_score = 0.0
        eli_score = 0.0

    return (rel_score + eli_score) / 100.0


def _normalize_retrieval_scores(retrieval_scores: dict, trial_ids: list[str]) -> dict[str, float]:
    values = {}
    max_abs = 0.0
    for trial_id in trial_ids:
        score = safe_float(retrieval_scores.get(trial_id, 0.0), 0.0)
        values[trial_id] = score
        max_abs = max(max_abs, abs(score))

    if max_abs <= eps:
        return {trial_id: 0.0 for trial_id in trial_ids}
    return {trial_id: score / max_abs for trial_id, score in values.items()}


def rank_trials_for_patient(
    matching_results: dict,
    aggregation_results: dict,
    retrieval_scores: dict | None = None,
    candidate_trial_ids: list[str] | None = None,
    verbose: bool = False,
):
    log_step("ranking", "start", verbose)
    log_step("ranking", f"matching results count={len(matching_results)}", verbose)
    log_step("ranking", f"aggregation results count={len(aggregation_results)}", verbose)
    retrieval_scores = retrieval_scores if isinstance(retrieval_scores, dict) else {}
    candidate_trial_ids = list(candidate_trial_ids or [])
    log_step("ranking", f"retrieval scores count={len(retrieval_scores)}", verbose)

    trial2score = {}
    trial_ids = list(dict.fromkeys(candidate_trial_ids + list(matching_results.keys()) + list(aggregation_results.keys())))
    normalized_retrieval_scores = _normalize_retrieval_scores(retrieval_scores, trial_ids)

    for trial_id in trial_ids:
        match_result = matching_results.get(trial_id, {})
        matching_score = get_matching_score(match_result)
        agg_score = get_agg_score(aggregation_results.get(trial_id, {}))
        retrieval_score = normalized_retrieval_scores.get(trial_id, 0.0)

        has_matching = trial_id in matching_results
        has_aggregation = trial_id in aggregation_results
        if has_matching or has_aggregation:
            # Reference formula: final_score = matching_score + agg_score
            final_score = matching_score + agg_score
        else:
            final_score = 0.35 * retrieval_score

        confidence = 0
        match_label = "unknown"
        ranking_source = "retrieval_only" if not (has_matching or has_aggregation) else "hybrid"
        if isinstance(match_result, dict):
            if "match" in match_result:
                confidence = match_result.get("confidence", 0)
                match_label = match_result.get("match", "unknown")
            elif "_meta" in match_result:
                meta = match_result.get("_meta", {}) if isinstance(match_result.get("_meta"), dict) else {}
                confidence = meta.get("matching_confidence", 0)
                if meta.get("hard_exclusion_flag"):
                    match_label = "no"
                elif matching_score > 0:
                    match_label = "yes"
                elif matching_score < 0:
                    match_label = "no"
        if not has_matching:
            confidence = retrieval_score
            match_label = "retrieval_only"

        trial2score[trial_id] = {
            "trial_id": trial_id,
            "matching_score": matching_score,
            "aggregation_score": agg_score,
            "retrieval_score": retrieval_score,
            "final_score": final_score,
            "score": final_score,
            "match_label": match_label,
            "confidence": confidence,
            "ranking_source": ranking_source,
        }

        log_step(
            "ranking",
            (
                f"trial={trial_id} match_score={matching_score:.4f} "
                f"agg_score={agg_score:.4f} retrieval_score={retrieval_score:.4f} "
                f"final={final_score:.4f}"
            ),
            verbose,
        )

    ranked_results = sorted(
        trial2score.values(),
        key=lambda x: (-safe_float(x.get("final_score", 0.0), 0.0), str(x.get("trial_id", ""))),
    )

    log_step("ranking", f"ranked trials count={len(ranked_results)}", verbose)
    if ranked_results:
        top_trials = [x["trial_id"] for x in ranked_results[:5]]
        log_step("ranking", f"top 5 trials={top_trials}", verbose)

    log_step("ranking", "done", verbose)
    return ranked_results


def summarize_ranking_result(result: list[dict]) -> dict:
    result = list(result or [])
    margin = compute_score_margin(result)
    confidence = safe_float(result[0].get("final_score", result[0].get("score", 0.0)), 0.0) if result else 0.0
    return {
        "ranked_results": result,
        "ranking_confidence": confidence,
        "score_margin": margin,
        "rerank_needed": bool(result and margin < 0.05),
    }
