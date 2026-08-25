from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import random
from pathlib import Path
from statistics import mean
from typing import Any

from trialcore.evaluation.module_evaluator import (
    _graded_recall_at_k,
    _load_qrels,
    _ndcg_at_k,
)
from trialcore.services.aggregation_service import (
    aggregate_for_patient,
)
from trialcore.services.matching_service import (
    _criterion_eligibility_features,
    _match_one_trial_trial_level,
    _trial_stage_utility,
    format_patient_text,
    match_one_trial,
)
from trialcore.services.ranking_service import (
    rank_trials_for_patient,
)
from trialcore.utils.result_utils import safe_float


METRICS = ("NDCG@10", "P@10", "MRR@10", "Recall@10")
GROUPS = ("R_retrieval", "A_trial", "B_direct_criterion", "C_two_stage")
CONTRASTS = {
    "A_minus_R_trial_contribution": ("A_trial", "R_retrieval"),
    "B_minus_R_criterion_contribution": ("B_direct_criterion", "R_retrieval"),
    "C_minus_A_stage2_contribution": ("C_two_stage", "A_trial"),
    "C_minus_B_trial_gating_contribution": ("C_two_stage", "B_direct_criterion"),
    "C_minus_R_full_contribution": ("C_two_stage", "R_retrieval"),
}


def atomic_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def load_jsonl(path: Path) -> dict[str, dict]:
    output: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                output[str(item["_id"])] = item
    return output


def direct_criterion_result(result: dict) -> dict:
    decorated = copy.deepcopy(result)
    features = _criterion_eligibility_features(decorated)
    meta = decorated.get("_meta", {}) if isinstance(decorated.get("_meta"), dict) else {}
    signed = float(features["criterion_signed_score"])
    if features.get("hard_exclusion") or signed <= -0.35:
        eligibility_class = "relevant-but-excluded"
    elif signed >= -0.1:
        eligibility_class = "eligible"
    else:
        eligibility_class = "uncertain"
    decorated["_meta"] = {
        **meta,
        **features,
        "two_stage": True,
        "stage": "criterion_verified",
        "eligibility_class": eligibility_class,
        "ablation_group": "B_direct_criterion",
    }
    return decorated


def metric_vector(ranked_ids: list[str], qrels: dict[str, float]) -> list[float]:
    top10 = ranked_ids[:10]
    relevance = [qrels.get(trial_id, 0.0) for trial_id in top10]
    return [
        _ndcg_at_k(relevance, list(qrels.values()), 10),
        sum(relevance) / 20.0,
        next((1.0 / rank for rank, rel in enumerate(relevance, 1) if rel >= 1), 0.0),
        _graded_recall_at_k(top10, qrels, 10) or 0.0,
    ]


def bootstrap_ci(values: list[float], seed: int, samples: int) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    count = len(values)
    draws = [
        sum(values[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    draws.sort()
    return [
        draws[int(samples * 0.025)],
        draws[int(samples * 0.975)],
    ]


def run_patient(
    patient_id: str,
    patient_text: str,
    retrieval: dict,
    c_patient: dict,
    trial_info: dict[str, dict],
    model: str,
    trial_top_n: int,
    criterion_top_k: int,
    workers: int,
) -> dict:
    retrieval_ids = [
        str(value) for value in retrieval.get("retrieved_trial_ids", [])
    ][:trial_top_n]
    if len(retrieval_ids) < trial_top_n:
        retrieval_ids = [
            str(value) for value in retrieval.get("candidate_trial_ids", [])
        ][:trial_top_n]
    if len(retrieval_ids) != trial_top_n:
        raise ValueError(
            f"{patient_id}: expected {trial_top_n} retrieval candidates, "
            f"found {len(retrieval_ids)}"
        )
    missing_trials = [trial_id for trial_id in retrieval_ids if trial_id not in trial_info]
    if missing_trials:
        raise KeyError(f"{patient_id}: missing trial records: {missing_trials}")

    c_key = f"trial{trial_top_n}_criterion{criterion_top_k}"
    c_ranking = c_patient.get("ranked_by_config", {}).get(c_key)
    if not isinstance(c_ranking, list) or len(c_ranking) != trial_top_n:
        raise ValueError(f"{patient_id}: missing complete C ranking for {c_key}")

    retrieval_scores = retrieval.get("retrieval_scores", {})
    formatted = format_patient_text(patient_text)

    def run_trial_stage(trial_id: str) -> tuple[str, dict]:
        trial = copy.deepcopy(trial_info[trial_id])
        trial["NCTID"] = trial_id
        result = _match_one_trial_trial_level(
            trial, formatted, model, False
        )
        if not isinstance(result, dict) or str(result.get("match", "")).lower() not in {
            "yes",
            "no",
            "unknown",
        }:
            raise RuntimeError(f"invalid trial result for {trial_id}: {result}")
        return trial_id, result

    stage1: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(max(1, workers), trial_top_n)
    ) as executor:
        for trial_id, result in executor.map(run_trial_stage, retrieval_ids):
            stage1[trial_id] = result

    max_retrieval = max(
        [abs(safe_float(value, 0.0)) for value in retrieval_scores.values()]
        or [0.0]
    )

    def pre_score(trial_id: str) -> float:
        retrieval_score = safe_float(retrieval_scores.get(trial_id, 0.0), 0.0)
        retrieval_utility = (
            retrieval_score / max_retrieval if max_retrieval else 0.0
        )
        return (
            0.8 * _trial_stage_utility(stage1[trial_id])
            + 0.2 * retrieval_utility
        )

    a_ids = sorted(retrieval_ids, key=lambda trial_id: (-pre_score(trial_id), trial_id))

    raw_top_k = retrieval_ids[:criterion_top_k]

    def run_criterion_stage(trial_id: str) -> tuple[str, dict]:
        trial = copy.deepcopy(trial_info[trial_id])
        trial["NCTID"] = trial_id
        result = match_one_trial(trial, formatted, model, False)
        if not isinstance(result, dict) or result.get("matching_error"):
            raise RuntimeError(f"invalid criterion result for {trial_id}: {result}")
        return trial_id, direct_criterion_result(result)

    b_matching: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(max(1, workers), criterion_top_k)
    ) as executor:
        for trial_id, result in executor.map(run_criterion_stage, raw_top_k):
            b_matching[trial_id] = result

    b_trials = []
    for trial_id in raw_top_k:
        trial = copy.deepcopy(trial_info[trial_id])
        trial["NCTID"] = trial_id
        b_trials.append(trial)
    b_aggregation = aggregate_for_patient(
        patient_text,
        b_matching,
        b_trials,
        model,
        False,
    )
    aggregation_errors = [
        trial_id
        for trial_id in raw_top_k
        if trial_id not in b_aggregation
        or not isinstance(b_aggregation[trial_id], dict)
        or b_aggregation[trial_id].get("aggregation_error")
    ]
    if aggregation_errors:
        raise RuntimeError(f"aggregation failed for {aggregation_errors}")

    b_ranking = rank_trials_for_patient(
        b_matching,
        b_aggregation,
        retrieval_scores,
        retrieval_ids,
        False,
    )
    if len(b_ranking) != trial_top_n:
        raise RuntimeError(
            f"{patient_id}: B ranking has {len(b_ranking)} rows, "
            f"expected {trial_top_n}"
        )

    return {
        "patient_id": patient_id,
        "N": trial_top_n,
        "K": criterion_top_k,
        "retrieval_ids": retrieval_ids,
        "A_trial_ids": a_ids,
        "A_trial_results": stage1,
        "A_pre_scores": {
            trial_id: round(pre_score(trial_id), 8) for trial_id in retrieval_ids
        },
        "B_verified_ids": raw_top_k,
        "B_matching_results": b_matching,
        "B_aggregation_results": b_aggregation,
        "B_ranked_results": b_ranking,
        "C_ranked_results": c_ranking,
    }


def build_report(
    dataset: str,
    completed: dict[str, dict],
    qrels: dict[str, dict[str, float]],
    model: str,
    trial_top_n: int,
    criterion_top_k: int,
    bootstrap_samples: int,
    retrieval_path: Path,
    grid_checkpoint_path: Path,
    checkpoint_path: Path,
) -> dict:
    patient_ids = [patient_id for patient_id in qrels if patient_id in completed]
    if len(patient_ids) != len(qrels):
        missing = [patient_id for patient_id in qrels if patient_id not in completed]
        raise RuntimeError(f"{dataset}: missing paired patients: {missing}")

    vectors: dict[str, list[list[float]]] = {group: [] for group in GROUPS}
    patient_metrics: dict[str, dict] = {}
    for patient_id in patient_ids:
        result = completed[patient_id]
        rankings = {
            "R_retrieval": result["retrieval_ids"],
            "A_trial": result["A_trial_ids"],
            "B_direct_criterion": [
                str(row["trial_id"]) for row in result["B_ranked_results"]
            ],
            "C_two_stage": [
                str(row["trial_id"]) for row in result["C_ranked_results"]
            ],
        }
        patient_metrics[patient_id] = {}
        for group, ids in rankings.items():
            vector = metric_vector(ids, qrels[patient_id])
            vectors[group].append(vector)
            patient_metrics[patient_id][group] = {
                metric: vector[index] for index, metric in enumerate(METRICS)
            }

    metric_report: dict[str, dict] = {}
    for metric_index, metric in enumerate(METRICS):
        values = {
            group: [row[metric_index] for row in vectors[group]]
            for group in GROUPS
        }
        comparisons = {}
        for contrast_index, (name, (left, right)) in enumerate(CONTRASTS.items()):
            deltas = [
                left_value - right_value
                for left_value, right_value in zip(values[left], values[right])
            ]
            comparisons[name] = {
                "absolute_delta": mean(deltas),
                "paired_bootstrap_95ci": bootstrap_ci(
                    deltas,
                    seed=20260729 + metric_index * 100 + contrast_index,
                    samples=bootstrap_samples,
                ),
                "win_tie_loss": [
                    sum(value > 1e-12 for value in deltas),
                    sum(abs(value) <= 1e-12 for value in deltas),
                    sum(value < -1e-12 for value in deltas),
                ],
            }
        metric_report[metric] = {
            "group_means": {
                group: mean(group_values)
                for group, group_values in values.items()
            },
            "paired_contrasts": comparisons,
        }

    return {
        "dataset": dataset,
        "model": model,
        "final_parameters": {"N": trial_top_n, "K": criterion_top_k},
        "num_qrels_patients": len(qrels),
        "num_paired_patients": len(patient_ids),
        "paired_patient_ids": patient_ids,
        "groups": {
            "R": f"Retrieval-only over fixed Top-{trial_top_n}",
            "A": f"Retrieval Top-{trial_top_n} -> Trial-level reranking",
            "B": (
                f"Retrieval Top-{trial_top_n} -> raw Retrieval Top-"
                f"{criterion_top_k} Criterion + aggregation"
            ),
            "C": (
                f"Retrieval Top-{trial_top_n} -> Trial reranking -> Top-"
                f"{criterion_top_k} Criterion + full two-stage ranking"
            ),
        },
        "fixed_pairing": {
            "same_retrieval_candidates": True,
            "retrieval_cache": str(retrieval_path),
            "C_grid_checkpoint": str(grid_checkpoint_path),
            "AB_checkpoint": str(checkpoint_path),
        },
        "metrics": metric_report,
        "per_patient_metrics": patient_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--grid-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--trial-top-n", type=int, default=100)
    parser.add_argument("--criterion-top-k", type=int, default=5)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()

    queries = load_jsonl(args.repo_root / "dataset" / args.dataset / "queries.jsonl")
    trial_info = json.loads(
        (args.repo_root / "dataset" / "trial_info.json").read_text(encoding="utf-8")
    )
    qrels = _load_qrels(
        str(args.repo_root / "dataset" / args.dataset / "qrels" / "test.tsv")
    )
    retrieval_path = args.grid_dir / "retrieval_cache" / f"{args.dataset}.json"
    grid_checkpoint_path = args.grid_dir / "checkpoints" / f"{args.dataset}.json"
    retrieval_cache = json.loads(retrieval_path.read_text(encoding="utf-8"))
    c_checkpoint = json.loads(grid_checkpoint_path.read_text(encoding="utf-8"))

    checkpoint_path = args.output_dir / "checkpoints" / f"{args.dataset}_AB.json"
    failures_path = args.output_dir / "failures" / f"{args.dataset}.json"
    completed = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.exists()
        else {}
    )
    failures = (
        json.loads(failures_path.read_text(encoding="utf-8"))
        if failures_path.exists()
        else {}
    )

    for index, patient_id in enumerate(qrels, 1):
        if patient_id in completed:
            print(f"[RABC] skip completed {patient_id}", flush=True)
            continue
        if patient_id not in queries:
            failures[patient_id] = {"error": "missing query"}
            atomic_save(failures_path, failures)
            continue
        if patient_id not in retrieval_cache or patient_id not in c_checkpoint:
            failures[patient_id] = {"error": "missing retrieval or C checkpoint"}
            atomic_save(failures_path, failures)
            continue
        try:
            completed[patient_id] = run_patient(
                patient_id=patient_id,
                patient_text=str(queries[patient_id]["text"]),
                retrieval=retrieval_cache[patient_id],
                c_patient=c_checkpoint[patient_id],
                trial_info=trial_info,
                model=args.model,
                trial_top_n=args.trial_top_n,
                criterion_top_k=args.criterion_top_k,
                workers=args.workers,
            )
            failures.pop(patient_id, None)
            atomic_save(checkpoint_path, completed)
            atomic_save(failures_path, failures)
            print(
                f"[RABC] done {index}/{len(qrels)} {patient_id} "
                f"N={args.trial_top_n} K={args.criterion_top_k}",
                flush=True,
            )
        except Exception as exc:
            failures[patient_id] = {
                "patient_id": patient_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
            atomic_save(failures_path, failures)
            print(f"[RABC] failed {patient_id}: {exc}", flush=True)

    if len(completed) != len(qrels):
        print(
            f"[RABC] incomplete dataset={args.dataset} "
            f"completed={len(completed)}/{len(qrels)} failures={len(failures)}",
            flush=True,
        )
        return 1

    report = build_report(
        dataset=args.dataset,
        completed=completed,
        qrels=qrels,
        model=args.model,
        trial_top_n=args.trial_top_n,
        criterion_top_k=args.criterion_top_k,
        bootstrap_samples=args.bootstrap_samples,
        retrieval_path=retrieval_path,
        grid_checkpoint_path=grid_checkpoint_path,
        checkpoint_path=checkpoint_path,
    )
    report["failure_count"] = len(failures)
    report_path = args.output_dir / f"{args.dataset}_RABC_paired.json"
    atomic_save(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
