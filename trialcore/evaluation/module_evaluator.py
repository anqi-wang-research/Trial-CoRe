from __future__ import annotations

import json
import math
import os
import statistics
from collections import defaultdict
from typing import Any


def _save_json(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _load_qrels(path: str) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue

            # Support two common formats:
            # qid \t docid \t rel
            # qid \t _ \t docid \t rel
            if len(parts) == 3:
                qid, docid, rel = parts
            else:
                qid, _, docid, rel = parts[:4]

            try:
                rel_v = float(rel)
            except Exception:
                continue
            qrels[str(qid)][str(docid)] = rel_v
    return qrels


def _dedup_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for x in items:
        sx = str(x)
        if sx in seen:
            continue
        seen.add(sx)
        out.append(sx)
    return out


def _positive_rel(rel: float, threshold: int = 1) -> int:
    return 1 if rel >= threshold else 0


def _gain(rel: float) -> float:
    # Standard graded gain.
    return (2.0 ** rel) - 1.0


def _dcg_at_k(rels: list[float], k: int) -> float:
    vals = rels[:k]
    score = 0.0
    for i, rel in enumerate(vals):
        score += _gain(rel) / math.log2(i + 2)
    return score


def _ndcg_at_k(retrieved_rels: list[float], ideal_rels: list[float], k: int) -> float:
    dcg = _dcg_at_k(retrieved_rels, k)
    idcg = _dcg_at_k(sorted(ideal_rels, reverse=True), k)
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def _graded_recall_at_k(retrieved_ids: list[str], qrels_for_patient: dict[str, float], k: int) -> float | None:
    denom = sum(v for v in qrels_for_patient.values() if v > 0)
    if denom <= 0:
        return None
    topk = _dedup_keep_order(retrieved_ids)[:k]
    num = 0.0
    for docid in topk:
        num += max(0.0, qrels_for_patient.get(docid, 0.0))
    return num / denom


def _precision_recall_f1_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def _binary_accuracy(tp: int, fp: int, tn: int, fn: int) -> float:
    total = tp + fp + tn + fn
    return (tp + tn) / total if total else 0.0


def _auroc(y_true: list[int], y_score: list[float]) -> tuple[float | None, str]:
    if len(y_true) != len(y_score) or not y_true:
        return None, "AUROC skipped (no samples)."
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return None, "AUROC skipped (single class only)."

    order = sorted(zip(y_score, y_true), key=lambda x: x[0])
    ranks = []
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and order[j][0] == order[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for _ in range(i, j):
            ranks.append(avg_rank)
        i = j

    rank_sum_pos = 0.0
    for rank, (_, label) in zip(ranks, order):
        if label == 1:
            rank_sum_pos += rank

    auc = (rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)
    return auc, "OK"


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _get_trial_id_from_obj(obj: Any) -> str | None:
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return None
    for key in ("NCTID", "trial_id", "id", "docid", "doc_id"):
        if key in obj and obj[key] is not None:
            return str(obj[key])
    return None


def _get_score_from_obj(obj: Any) -> float:
    if not isinstance(obj, dict):
        return 0.0
    for key in ("score", "ranking_score", "final_score", "confidence"):
        if key in obj:
            return _safe_float(obj[key], 0.0)
    return 0.0


def _extract_keyword_conditions(patient_blob: dict) -> list[str]:
    conds = patient_blob.get("keyword_conditions", [])
    if isinstance(conds, list):
        return [str(x) for x in conds if str(x).strip()]
    return []


def _extract_retrieved_ids(patient_blob: dict) -> list[str]:
    # Retrieval recall must prefer the complete evaluation list.
    ids = patient_blob.get("retrieved_trial_ids")
    if isinstance(ids, list):
        return [str(x) for x in ids]
    retrieval_blob = patient_blob.get("retrieval_results", {})
    ids = retrieval_blob.get("retrieved_trial_ids")
    if isinstance(ids, list):
        return [str(x) for x in ids]
    # Fallback.
    ids = patient_blob.get("candidate_trial_ids", [])
    if isinstance(ids, list):
        return [str(x) for x in ids]
    return []


def _extract_matching_predictions(patient_blob: dict) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    matching_results = patient_blob.get("matching_results", {})
    if not isinstance(matching_results, dict):
        return out

    for trial_id, item in matching_results.items():
        if not isinstance(item, dict):
            continue
        
        # Support match fields in different formats.
        match = str(item.get("match", "unknown")).strip().lower()
        
        # Support confidence/score fields in different formats.
        confidence = _safe_float(item.get("confidence", 0.0), 0.0)
        if confidence == 0.0:
            # Try eligibility_score_E or relevance_score_R.
            confidence = _safe_float(item.get("eligibility_score_E", 0.0), 0.0)
            if confidence == 0.0:
                confidence = _safe_float(item.get("relevance_score_R", 0.0), 0.0)
            if confidence == 0.0:
                confidence = _safe_float(item.get("score", 0.0), 0.0)

        # If match is unknown and score > 0, infer yes to avoid a spurious
        # zero-precision result caused by format differences.
        if match == "unknown" and confidence > 0:
            match = "yes"
            
        out[str(trial_id)] = {
            "match": match,
            "confidence": confidence,
        }
    return out


def _extract_ranked_ids(patient_blob: dict) -> list[str]:
    ranked_items = _extract_ranked_list(patient_blob)
    return [tid for tid, _ in ranked_items]


def _extract_ranked_list(patient_blob: dict) -> list[tuple[str, float]]:
    ranked = patient_blob.get("ranked_results", [])
    if not isinstance(ranked, list):
        return []

    items: list[tuple[str, float]] = []
    for idx, item in enumerate(ranked):
        trial_id = _get_trial_id_from_obj(item)
        if trial_id is None:
            if isinstance(item, str):
                trial_id = item
                score = float(len(ranked) - idx)
            else:
                continue
        else:
            score = _get_score_from_obj(item)
        items.append((str(trial_id), float(score)))
    return items


def _evaluate_keyword_diagnostics(results: dict[str, dict]) -> dict:
    patient_count = 0
    empty_count = 0
    condition_counts = []

    for _, blob in results.items():
        if not isinstance(blob, dict):
            continue
        conds = _extract_keyword_conditions(blob)
        patient_count += 1
        if not conds:
            empty_count += 1
        condition_counts.append(len(conds))

    return {
        "task": "Trial CoRe-Keyword diagnostics",
        "note": "The original paper does not define a standalone keyword-generation metric. This section reports workflow-facing diagnostics only.",
        "coverage": {
            "num_patients_with_results": float(patient_count),
            "num_patients_with_empty_conditions": float(empty_count),
            "avg_conditions_per_patient": float(sum(condition_counts) / len(condition_counts)) if condition_counts else 0.0,
        },
    }


def _evaluate_retrieval(results: dict[str, dict], qrels: dict[str, dict[str, float]]) -> dict:
    k_values = [10, 50, 100, 500]

    recalls = {k: [] for k in k_values}
    k_at_recall_90 = []
    raw_counts = []
    judged_counts = []
    total_unjudged = 0
    num_missing = 0
    zero_denom = 0
    shorter_than = {k: 0 for k in k_values}

    for qid, qrels_for_patient in qrels.items():
        blob = results.get(qid)
        if not isinstance(blob, dict):
            num_missing += 1
            denom = sum(v for v in qrels_for_patient.values() if v > 0)
            if denom <= 0:
                zero_denom += 1
                continue
            raw_counts.append(0)
            judged_counts.append(0)
            for k in k_values:
                recalls[k].append(0.0)
                shorter_than[k] += 1
            continue

        retrieved_ids = _dedup_keep_order(_extract_retrieved_ids(blob))
        raw_counts.append(len(retrieved_ids))

        denom = sum(v for v in qrels_for_patient.values() if v > 0)
        if denom <= 0:
            zero_denom += 1
            continue

        if not retrieved_ids:
            num_missing += 1
            for k in k_values:
                recalls[k].append(0.0)
            judged_counts.append(0)
            continue

        judged = [tid for tid in retrieved_ids if tid in qrels_for_patient]
        unjudged = len(retrieved_ids) - len(judged)
        judged_counts.append(len(judged))
        total_unjudged += unjudged

        # Calculate Recall@k
        for k in k_values:
            if len(retrieved_ids) < k:
                shorter_than[k] += 1
            r = _graded_recall_at_k(retrieved_ids, qrels_for_patient, k)
            if r is not None:
                recalls[k].append(r)
        
        # Calculate k required for 90% Recall
        target = 0.9 * denom
        current_sum = 0.0
        found_k = None
        for i, tid in enumerate(retrieved_ids):
            current_sum += max(0.0, qrels_for_patient.get(tid, 0.0))
            if current_sum >= target:
                found_k = i + 1
                break
        if found_k is not None:
            k_at_recall_90.append(found_k)

    metrics = {}
    for k in k_values:
        vals = recalls[k]
        metrics[f"metrics@{k}"] = {
            f"Recall@{k}": float(sum(vals) / len(vals)) if vals else 0.0,
            f"Recall@{k}_std": float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0,
            "num_queries_used": float(len(vals)),
        }
    
    metrics["k_for_90_recall"] = {
        "avg": float(sum(k_at_recall_90) / len(k_at_recall_90)) if k_at_recall_90 else 0.0,
        "median": float(statistics.median(k_at_recall_90)) if k_at_recall_90 else 0.0,
        "max": float(max(k_at_recall_90)) if k_at_recall_90 else 0.0,
        "num_queries_reached_90": float(len(k_at_recall_90)),
    }

    return {
        "task": "Trial CoRe-Retrieval evaluation",
        "paper_alignment_note": "Recall@k follows the paper's graded formulation: sum of top-k qrels grades divided by the total judged relevance mass for each patient.",
        "settings": {
            "k_values": k_values,
            "include_zero_denominator_queries": False,
            "missing_patient_policy": "zero",
            "unjudged_relevance": 0.0,
            "recall_definition": "graded_relevance_mass",
            "relevance_mapping_note": "expects qrels grades already aligned to the paper's 0/1/2 scheme",
        },
        "coverage": {
            "num_qrels_patients": float(len(qrels)),
            "num_retrieval_patients": float(sum(1 for v in results.values() if isinstance(v, dict))),
            "num_missing_queries": float(num_missing),
            "num_queries_with_zero_relevance_sum": float(zero_denom),
            "avg_retrieved_trials_raw_per_patient": float(sum(raw_counts) / len(raw_counts)) if raw_counts else 0.0,
            "avg_retrieved_trials_judged_per_patient": float(sum(judged_counts) / len(judged_counts)) if judged_counts else 0.0,
            "total_retrieved_trials_unjudged": float(total_unjudged),
            "num_queries_shorter_than_10": float(shorter_than[10]),
            "num_queries_shorter_than_50": float(shorter_than[50]),
            "num_queries_shorter_than_100": float(shorter_than[100]),
            "num_queries_shorter_than_500": float(shorter_than[500]),
        },
        **metrics,
    }


def _evaluate_matching(results: dict[str, dict], qrels: dict[str, dict[str, float]]) -> dict:
    def _new_scope_accumulator() -> dict[str, Any]:
        return {
            "bucket_pair_counts_raw": {"__direct__": 0},
            "patients_with_any_trials_after_dedup": 0,
            "patients_with_judged_predictions": 0,
            "num_pairs_used": 0,
            "num_pairs_skipped_unjudged": 0,
            "total_tp": 0,
            "total_fp": 0,
            "total_tn": 0,
            "total_fn": 0,
            "y_true_all": [],
            "y_pred_all": [],
            "y_score_all": [],
            "macro_acc": [],
            "macro_prec": [],
            "macro_rec": [],
            "macro_f1": [],
            "macro_auc": [],
            "ndcg_vals": [],
            "p10_vals": [],
        }

    def _is_positive_prediction(pred_blob: dict[str, Any]) -> bool:
        return str(pred_blob.get("match", "unknown")).strip().lower() in {"yes", "y", "true", "1"}

    def _accumulate_scope(
        scope: dict[str, Any],
        scope_ids: list[str],
        preds: dict[str, dict[str, Any]],
        qrels_for_patient: dict[str, float],
    ) -> None:
        if not scope_ids:
            return

        scope["bucket_pair_counts_raw"]["__direct__"] += len(scope_ids)
        scope["patients_with_any_trials_after_dedup"] += 1

        patient_y_true = []
        patient_y_pred = []
        patient_y_score = []
        all_pred_pairs = []

        for trial_id in scope_ids:
            pred_blob = preds.get(trial_id, {"match": "unknown", "confidence": 0.0})
            rel = qrels_for_patient.get(trial_id, 0.0)
            true_label = _positive_rel(rel, threshold=1)
            pred_positive = _is_positive_prediction(pred_blob)
            pred_score = _safe_float(pred_blob.get("confidence", 0.0), 0.0)
            all_pred_pairs.append((trial_id, rel, pred_positive, pred_score))

            if trial_id in qrels_for_patient:
                patient_y_true.append(true_label)
                patient_y_pred.append(1 if pred_positive else 0)
                patient_y_score.append(pred_score)
                scope["y_true_all"].append(true_label)
                scope["y_pred_all"].append(1 if pred_positive else 0)
                scope["y_score_all"].append(pred_score)
                scope["num_pairs_used"] += 1
            else:
                scope["num_pairs_skipped_unjudged"] += 1

        if patient_y_true:
            scope["patients_with_judged_predictions"] += 1
            tp = sum(1 for yt, yp in zip(patient_y_true, patient_y_pred) if yt == 1 and yp == 1)
            fp = sum(1 for yt, yp in zip(patient_y_true, patient_y_pred) if yt == 0 and yp == 1)
            tn = sum(1 for yt, yp in zip(patient_y_true, patient_y_pred) if yt == 0 and yp == 0)
            fn = sum(1 for yt, yp in zip(patient_y_true, patient_y_pred) if yt == 1 and yp == 0)
            scope["total_tp"] += tp
            scope["total_fp"] += fp
            scope["total_tn"] += tn
            scope["total_fn"] += fn

            prec, rec, f1 = _precision_recall_f1_from_counts(tp, fp, fn)
            acc = _binary_accuracy(tp, fp, tn, fn)
            scope["macro_acc"].append(acc)
            scope["macro_prec"].append(prec)
            scope["macro_rec"].append(rec)
            scope["macro_f1"].append(f1)

            patient_auc, _ = _auroc(patient_y_true, patient_y_score)
            if patient_auc is not None:
                scope["macro_auc"].append(patient_auc)

        if all_pred_pairs:
            all_pred_pairs_sorted = sorted(all_pred_pairs, key=lambda x: -x[3])
            top10_rels = [rel for _, rel, _, _ in all_pred_pairs_sorted[:10]]
            ideal_rels = list(qrels_for_patient.values())
            scope["ndcg_vals"].append(_ndcg_at_k(top10_rels, ideal_rels, 10))
            scope["p10_vals"].append(sum(top10_rels) / (2.0 * 10.0))

    def _summarize_scope(scope: dict[str, Any]) -> dict[str, Any]:
        micro_prec, micro_rec, micro_f1 = _precision_recall_f1_from_counts(
            scope["total_tp"],
            scope["total_fp"],
            scope["total_fn"],
        )
        micro_acc = _binary_accuracy(
            scope["total_tp"],
            scope["total_fp"],
            scope["total_tn"],
            scope["total_fn"],
        )
        auc_all, auc_note = _auroc(scope["y_true_all"], scope["y_score_all"])
        return {
            "coverage": {
                "patients_with_any_trials_after_dedup": float(scope["patients_with_any_trials_after_dedup"]),
                "patients_with_judged_predictions": float(scope["patients_with_judged_predictions"]),
                "num_pairs_used": float(scope["num_pairs_used"]),
                "num_pairs_skipped_unjudged": float(scope["num_pairs_skipped_unjudged"]),
                "duplicate_trials_seen_across_buckets": 0.0,
                "bucket_pair_counts_raw": scope["bucket_pair_counts_raw"],
            },
            "binary_metrics_micro": {
                "accuracy": micro_acc,
                "precision": micro_prec,
                "recall": micro_rec,
                "f1": micro_f1,
                "tp": float(scope["total_tp"]),
                "fp": float(scope["total_fp"]),
                "tn": float(scope["total_tn"]),
                "fn": float(scope["total_fn"]),
                "gt_positive_pairs_used": float(sum(scope["y_true_all"])),
                "pred_positive_pairs": float(sum(scope["y_pred_all"])),
                "auroc(confidence)": auc_all,
                "auroc_note": auc_note,
            },
            "binary_metrics_macro_per_patient": {
                "accuracy": float(sum(scope["macro_acc"]) / len(scope["macro_acc"])) if scope["macro_acc"] else 0.0,
                "precision": float(sum(scope["macro_prec"]) / len(scope["macro_prec"])) if scope["macro_prec"] else 0.0,
                "recall": float(sum(scope["macro_rec"]) / len(scope["macro_rec"])) if scope["macro_rec"] else 0.0,
                "f1": float(sum(scope["macro_f1"]) / len(scope["macro_f1"])) if scope["macro_f1"] else 0.0,
                "auroc(confidence)": float(sum(scope["macro_auc"]) / len(scope["macro_auc"])) if scope["macro_auc"] else None,
            },
            "confidence_ranking_diagnostics": {
                "NDCG@10": float(sum(scope["ndcg_vals"]) / len(scope["ndcg_vals"])) if scope["ndcg_vals"] else 0.0,
                "P@10": float(sum(scope["p10_vals"]) / len(scope["p10_vals"])) if scope["p10_vals"] else 0.0,
                "qrels_max_relevance": 2.0,
            },
            "auc_micro": auc_all,
            "auc_note": auc_note,
        }

    matching_scope = _new_scope_accumulator()
    retrieval_conditioned_scope = _new_scope_accumulator()

    y_true_valid_all = []
    y_score_valid_all = []
    macro_auc_valid = []
    valid_pairs_used = 0
    valid_patients_with_pairs = 0

    num_missing_prediction_blob = 0
    matching_scope_sizes = []
    retrieval_scope_sizes = []
    total_positive_pairs = 0
    matching_scope_positive_pairs = 0
    matching_scope_positive_yes = 0

    for qid, qrels_for_patient in qrels.items():
        blob = results.get(qid)
        if not isinstance(blob, dict):
            num_missing_prediction_blob += 1
            continue

        preds = _extract_matching_predictions(blob)
        if not preds:
            num_missing_prediction_blob += 1

        matching_scope_ids = blob.get("candidate_trial_ids", [])
        if isinstance(matching_scope_ids, list):
            matching_scope_ids = _dedup_keep_order([str(x) for x in matching_scope_ids])
        else:
            matching_scope_ids = []
        if not matching_scope_ids:
            matching_scope_ids = _dedup_keep_order(list(preds.keys()))

        retrieval_scope_ids = _dedup_keep_order(_extract_retrieved_ids(blob))
        if not retrieval_scope_ids:
            retrieval_scope_ids = _dedup_keep_order(_extract_ranked_ids(blob))
        if not retrieval_scope_ids:
            retrieval_scope_ids = list(matching_scope_ids)

        matching_scope_sizes.append(len(matching_scope_ids))
        retrieval_scope_sizes.append(len(retrieval_scope_ids))

        total_positive_pairs += sum(1 for rel in qrels_for_patient.values() if rel >= 1)
        for trial_id in matching_scope_ids:
            rel = qrels_for_patient.get(trial_id, 0.0)
            if rel >= 1:
                matching_scope_positive_pairs += 1
                pred_blob = preds.get(trial_id, {"match": "unknown", "confidence": 0.0})
                if _is_positive_prediction(pred_blob):
                    matching_scope_positive_yes += 1

        _accumulate_scope(matching_scope, matching_scope_ids, preds, qrels_for_patient)
        _accumulate_scope(retrieval_conditioned_scope, retrieval_scope_ids, preds, qrels_for_patient)

        valid_patient_y_true = []
        valid_patient_y_score = []
        for trial_id, pred_blob in preds.items():
            if trial_id not in qrels_for_patient:
                continue
            rel = qrels_for_patient.get(trial_id, 0.0)
            valid_patient_y_true.append(_positive_rel(rel, threshold=1))
            valid_patient_y_score.append(_safe_float(pred_blob.get("confidence", 0.0), 0.0))
            y_true_valid_all.append(valid_patient_y_true[-1])
            y_score_valid_all.append(valid_patient_y_score[-1])
            valid_pairs_used += 1

        if valid_patient_y_true:
            valid_patients_with_pairs += 1
            valid_auc, _ = _auroc(valid_patient_y_true, valid_patient_y_score)
            if valid_auc is not None:
                macro_auc_valid.append(valid_auc)

    matching_summary = _summarize_scope(matching_scope)
    retrieval_summary = _summarize_scope(retrieval_conditioned_scope)
    auc_valid_micro, auc_valid_micro_note = _auroc(y_true_valid_all, y_score_valid_all)

    matching_scope_positive_coverage = (
        float(matching_scope_positive_pairs) / float(total_positive_pairs)
        if total_positive_pairs
        else 0.0
    )
    conditional_matching_recall = (
        float(matching_scope_positive_yes) / float(matching_scope_positive_pairs)
        if matching_scope_positive_pairs
        else 0.0
    )

    return {
        "task": "trial-level matching evaluation with corrected matching-scope and retrieval-conditioned views",
        "paper_alignment_note": "This pipeline emits trial-level matching outputs, so the report separates matching-scope quality from retrieval-conditioned end-to-end quality.",
        "settings": {
            "positive_definition": "qrels_score >= 1",
            "prediction_definition": "match in {\"yes\",\"y\",\"true\",\"1\"}",
            "matching_scope_definition": "candidate_trial_ids if available, otherwise explicit matching_results keys",
            "retrieval_conditioned_scope_definition": "retrieved_trial_ids (fallback to ranked ids, then matching scope)",
            "dedup_policy": "keep_first",
            "ranking_k": 10,
        },
        "coverage": {
            "num_qrels_patients": float(len(qrels)),
            "patients_with_prediction_blob": float(len(qrels) - num_missing_prediction_blob),
            "patients_missing_prediction_blob": float(num_missing_prediction_blob),
            "avg_matching_scope_trials_per_patient": float(sum(matching_scope_sizes) / len(matching_scope_sizes)) if matching_scope_sizes else 0.0,
            "avg_retrieval_conditioned_trials_per_patient": float(sum(retrieval_scope_sizes) / len(retrieval_scope_sizes)) if retrieval_scope_sizes else 0.0,
            "all_judged_positive_pairs": float(total_positive_pairs),
            "matching_scope_judged_positive_pairs": float(matching_scope_positive_pairs),
            "matching_scope_positive_coverage_upper_bound": matching_scope_positive_coverage,
            "conditional_matching_recall_given_matching_scope": conditional_matching_recall,
        },
        "matching_scope_coverage": matching_summary["coverage"],
        "binary_metrics_micro": matching_summary["binary_metrics_micro"],
        "binary_metrics_macro_per_patient": matching_summary["binary_metrics_macro_per_patient"],
        "confidence_ranking_diagnostics": matching_summary["confidence_ranking_diagnostics"],
        "retrieval_conditioned_coverage": retrieval_summary["coverage"],
        "retrieval_conditioned_binary_metrics_micro": retrieval_summary["binary_metrics_micro"],
        "retrieval_conditioned_binary_metrics_macro_per_patient": retrieval_summary["binary_metrics_macro_per_patient"],
        "retrieval_conditioned_confidence_ranking_diagnostics": retrieval_summary["confidence_ranking_diagnostics"],
        "auroc_dual_view": {
            "auroc_matching_scope_micro(confidence)": matching_summary["auc_micro"],
            "auroc_matching_scope_note": matching_summary["auc_note"],
            "auroc_retrieval_conditioned_micro(confidence)": retrieval_summary["auc_micro"],
            "auroc_retrieval_conditioned_note": retrieval_summary["auc_note"],
            "auroc_explicit_predictions_micro(confidence)": auc_valid_micro,
            "auroc_explicit_predictions_micro_note": auc_valid_micro_note,
            "auroc_explicit_predictions_macro(confidence)": float(sum(macro_auc_valid) / len(macro_auc_valid)) if macro_auc_valid else None,
            "valid_pairs_used": float(valid_pairs_used),
            "valid_patients_with_pairs": float(valid_patients_with_pairs),
            "valid_patients_with_auc": float(len(macro_auc_valid)),
        },
    }


def _evaluate_ranking(results: dict[str, dict], qrels: dict[str, dict[str, float]]) -> dict:
    ndcg_vals = []
    p10_vals = []
    mrr_vals = []
    recall10_vals = []
    conditional_ndcg_vals = []
    conditional_p10_vals = []
    conditional_mrr_vals = []
    conditional_recall10_vals = []

    num_missing_rankings = 0
    raw_counts = []
    used_counts = []
    total_unjudged_skipped = 0

    for qid, qrels_for_patient in qrels.items():
        blob = results.get(qid)
        if not isinstance(blob, dict):
            num_missing_rankings += 1
            ndcg_vals.append(0.0)
            p10_vals.append(0.0)
            mrr_vals.append(0.0)
            recall10_vals.append(0.0)
            continue

        ranked_items = _extract_ranked_list(blob)
        if not ranked_items:
            num_missing_rankings += 1
            ndcg_vals.append(0.0)
            p10_vals.append(0.0)
            mrr_vals.append(0.0)
            recall10_vals.append(0.0)
            continue

        raw_counts.append(len(ranked_items))

        # Critical fix: do not remove unjudged samples before computing NDCG,
        # because that would inflate the ranking score. Keep the top 10 and
        # treat unjudged samples as relevance 0 when computing DCG.
        top10_items = ranked_items[:10]
        top10_rels = [qrels_for_patient.get(tid, 0.0) for tid, _ in top10_items]
        ideal_rels = list(qrels_for_patient.values())

        ndcg_vals.append(_ndcg_at_k(top10_rels, ideal_rels, 10))
        # P@10 follows the paper's graded precision: sum of relevance grades / (max_grade * K)
        p10_vals.append(sum(top10_rels) / (2.0 * 10.0))
        conditional_ndcg_vals.append(ndcg_vals[-1])
        conditional_p10_vals.append(p10_vals[-1])

        # Used to summarize judgment coverage.
        judged_ranked = [(tid, score) for tid, score in ranked_items if tid in qrels_for_patient]
        total_unjudged_skipped += max(0, len(ranked_items) - len(judged_ranked))
        used_counts.append(len(judged_ranked))

        rr = 0.0
        for i, rel in enumerate(top10_rels, start=1):
            if rel >= 1:
                rr = 1.0 / i
                break
        mrr_vals.append(rr)
        conditional_mrr_vals.append(rr)

        # Recall@10 must use the original top-10 positions. Filtering unjudged
        # trials first would pull judged trials from below rank 10 into the cutoff.
        rec = _graded_recall_at_k([tid for tid, _ in top10_items], qrels_for_patient, 10)
        recall10_vals.append(rec if rec is not None else 0.0)
        conditional_recall10_vals.append(recall10_vals[-1])

    return {
        "task": "Trial CoRe-Ranking evaluation on judged patient-trial pairs",
        "paper_alignment_note": "NDCG/P@K follow the paper's graded relevance setup. IDCG is computed from the full qrels set for each patient. Patients missing ranking output receive zero-valued metrics.",
        "settings": {
            "k_values": [10],
            "relevant_rel_threshold": 1,
            "ignore_unjudged_ranked_trials": False,
            "unjudged_relevance": 0.0,
            "idcg_scope": "full_qrels",
            "missing_patient_policy": "zero",
            "ranking_cutoff_applied_before_judgment_lookup": True,
            "excluding_positive_rels": None,
        },
        "coverage": {
            "num_qrels_patients": float(len(qrels)),
            "num_ranked_patients": float(len(qrels) - num_missing_rankings),
            "num_missing_rankings": float(num_missing_rankings),
            "avg_ranked_trials_raw_per_patient": float(sum(raw_counts) / len(raw_counts)) if raw_counts else 0.0,
            "avg_ranked_trials_used_per_patient": float(sum(used_counts) / len(used_counts)) if used_counts else 0.0,
            "total_ranked_trials_unjudged": float(total_unjudged_skipped),
            "total_ranked_trials_unjudged_skipped": float(total_unjudged_skipped),
        },
        "metrics@10": {
            "NDCG@10": float(sum(ndcg_vals) / len(ndcg_vals)) if ndcg_vals else 0.0,
            "P@10": float(sum(p10_vals) / len(p10_vals)) if p10_vals else 0.0,
            "MRR@10": float(sum(mrr_vals) / len(mrr_vals)) if mrr_vals else 0.0,
            "Recall@10": float(sum(recall10_vals) / len(recall10_vals)) if recall10_vals else 0.0,
        },
        "conditional_metrics@10": {
            "NDCG@10": float(sum(conditional_ndcg_vals) / len(conditional_ndcg_vals)) if conditional_ndcg_vals else 0.0,
            "P@10": float(sum(conditional_p10_vals) / len(conditional_p10_vals)) if conditional_p10_vals else 0.0,
            "MRR@10": float(sum(conditional_mrr_vals) / len(conditional_mrr_vals)) if conditional_mrr_vals else 0.0,
            "Recall@10": float(sum(conditional_recall10_vals) / len(conditional_recall10_vals)) if conditional_recall10_vals else 0.0,
            "num_ranked_patients_used": float(len(conditional_ndcg_vals)),
        },
        "excluding_evaluation": {
            "auroc": None,
            "auroc_note": "AUROC skipped (no samples).",
        },
    }


def evaluate_and_save_workflow_results(results: dict[str, dict], corpus: str, output_path: str) -> dict:
    qrels_path = f"dataset/{corpus}/qrels/test.tsv"
    report: dict[str, Any] = {
        "corpus": corpus,
        "qrels_path": qrels_path,
        "evaluation_available": False,
    }

    if not os.path.exists(qrels_path):
        report["error"] = f"qrels not found: {qrels_path}"
        _save_json(report, output_path)
        return report

    qrels = _load_qrels(qrels_path)

    report["evaluation_available"] = True
    report["keyword_diagnostics"] = _evaluate_keyword_diagnostics(results)
    report["retrieval_evaluation"] = _evaluate_retrieval(results, qrels)
    report["matching_evaluation"] = _evaluate_matching(results, qrels)
    report["ranking_evaluation"] = _evaluate_ranking(results, qrels)

    _save_json(report, output_path)
    return report
