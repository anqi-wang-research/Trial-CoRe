from __future__ import annotations

import argparse
import concurrent.futures
import copy
import glob
import json
import os
import random
from pathlib import Path
from statistics import mean
from typing import Any

from trialcore.evaluation.module_evaluator import (
    _evaluate_ranking,
    _extract_ranked_list,
    _graded_recall_at_k,
    _load_qrels,
    _ndcg_at_k,
)
from trialcore.services.aggregation_service import (
    aggregate_for_patient,
)
from trialcore.services.matching_service import (
    _criterion_eligibility_features,
    format_patient_text,
    match_one_trial,
)
from trialcore.services.ranking_service import (
    rank_trials_for_patient,
)


MODEL = "Qwen2.5-14B-Instruct"
METRIC_NAMES = ("NDCG@10", "P@10", "MRR@10", "Recall@10")


def load_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                rows[str(item["_id"])] = item
    return rows


def atomic_save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temp, path)


def find_full_result(results_root: Path, dataset: str) -> Path:
    pattern = str(
        results_root
        / f"two_stage_v2_14b_{dataset}"
        / "patient_level_workflow_full*.json"
    )
    paths = [
        Path(path)
        for path in glob.glob(pattern)
        if not path.endswith("_module_metrics.json")
    ]
    if not paths:
        raise FileNotFoundError(pattern)
    return paths[0]


def decorate_control_result(result: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(result)
    features = _criterion_eligibility_features(result)
    meta = result.get("_meta", {}) if isinstance(result.get("_meta"), dict) else {}
    signed = float(features["criterion_signed_score"])
    if features.get("hard_exclusion") or signed <= -0.35:
        label = "relevant-but-excluded"
    elif signed >= -0.1:
        label = "eligible"
    else:
        label = "uncertain"
    result["_meta"] = {
        **meta,
        **features,
        "two_stage": True,
        "stage": "criterion_verified",
        "eligibility_class": label,
        "ablation_group": "B_retrieval_top10_criterion",
    }
    return result


def stage1_ids(patient: dict) -> list[str]:
    rows = []
    for trial_id, result in patient.get("matching_results", {}).items():
        meta = result.get("_meta", {}) if isinstance(result, dict) else {}
        rows.append((str(trial_id), float(meta.get("pre_rerank_score", 0.0))))
    rows.sort(key=lambda row: (-row[1], row[0]))
    return [trial_id for trial_id, _ in rows]


def metric_vector(ranked_ids: list[str], qrels: dict[str, float]) -> list[float]:
    top10 = ranked_ids[:10]
    rels = [qrels.get(trial_id, 0.0) for trial_id in top10]
    return [
        _ndcg_at_k(rels, list(qrels.values()), 10),
        sum(rels) / 20.0,
        next((1.0 / rank for rank, rel in enumerate(rels, 1) if rel >= 1), 0.0),
        _graded_recall_at_k(top10, qrels, 10) or 0.0,
    ]


def bootstrap_ci(values: list[float], seed: int, samples: int = 20000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    count = len(values)
    boot = [
        sum(values[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    boot.sort()
    return [boot[int(samples * 0.025)], boot[int(samples * 0.975)]]


def build_comparison(
    dataset: str,
    c_results: dict[str, dict],
    b_results: dict[str, dict],
    qrels: dict[str, dict[str, float]],
) -> dict:
    vectors = {"A_trial_only": [], "B_direct_criterion": [], "C_two_stage": []}
    patient_ids = []
    for patient_id, patient_qrels in qrels.items():
        c_patient = c_results.get(patient_id)
        b_patient = b_results.get(patient_id)
        if not isinstance(c_patient, dict) or not isinstance(b_patient, dict):
            continue
        a_ids = stage1_ids(c_patient)
        b_ids = [trial_id for trial_id, _ in _extract_ranked_list(b_patient)]
        c_ids = [trial_id for trial_id, _ in _extract_ranked_list(c_patient)]
        if not a_ids or not b_ids or not c_ids:
            continue
        patient_ids.append(patient_id)
        vectors["A_trial_only"].append(metric_vector(a_ids, patient_qrels))
        vectors["B_direct_criterion"].append(metric_vector(b_ids, patient_qrels))
        vectors["C_two_stage"].append(metric_vector(c_ids, patient_qrels))

    metrics = {}
    for metric_index, metric_name in enumerate(METRIC_NAMES):
        a = [row[metric_index] for row in vectors["A_trial_only"]]
        b = [row[metric_index] for row in vectors["B_direct_criterion"]]
        c = [row[metric_index] for row in vectors["C_two_stage"]]
        c_minus_b = [cv - bv for cv, bv in zip(c, b)]
        c_minus_a = [cv - av for cv, av in zip(c, a)]
        metrics[metric_name] = {
            "A_trial_only": mean(a) if a else 0.0,
            "B_direct_criterion": mean(b) if b else 0.0,
            "C_two_stage": mean(c) if c else 0.0,
            "C_minus_B_trial_contribution": mean(c_minus_b) if c_minus_b else 0.0,
            "C_minus_B_bootstrap_95ci": bootstrap_ci(
                c_minus_b, 20260729 + metric_index
            ),
            "C_minus_B_win_tie_loss": [
                sum(value > 1e-12 for value in c_minus_b),
                sum(abs(value) <= 1e-12 for value in c_minus_b),
                sum(value < -1e-12 for value in c_minus_b),
            ],
            "C_minus_A_full_increment": mean(c_minus_a) if c_minus_a else 0.0,
        }
    return {
        "dataset": dataset,
        "num_paired_patients": len(patient_ids),
        "paired_patient_ids": patient_ids,
        "groups": {
            "A": "Retrieval Top-25 -> trial-level matching -> pre-rerank",
            "B": "Retrieval Top-25 -> raw retrieval Top-10 -> criterion -> aggregation -> rank",
            "C": "Retrieval Top-25 -> trial rerank Top-10 -> criterion -> aggregation -> rank",
        },
        "primary_contrast": "C_minus_B_trial_contribution",
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    dataset = args.dataset
    repo_root = Path(args.repo_root)
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    c_path = find_full_result(results_root, dataset)
    c_results = json.loads(c_path.read_text(encoding="utf-8"))
    queries = load_jsonl(repo_root / "dataset" / dataset / "queries.jsonl")
    trial_info = json.loads(
        (repo_root / "dataset" / "trial_info.json").read_text(encoding="utf-8")
    )
    qrels = _load_qrels(str(repo_root / "dataset" / dataset / "qrels" / "test.tsv"))

    checkpoint_path = output_dir / "control_checkpoints" / f"{dataset}_B_results.json"
    b_results = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.exists()
        else {}
    )

    for patient_index, (patient_id, c_patient) in enumerate(c_results.items(), 1):
        if patient_id in b_results and b_results[patient_id].get("ranked_results"):
            print(f"[B-control] skip completed {patient_id}", flush=True)
            continue
        if patient_id not in queries:
            print(f"[B-control] skip missing query {patient_id}", flush=True)
            continue

        try:
            retrieval_top10 = list(c_patient.get("candidate_trial_ids", []))[:10]
            top25 = list(c_patient.get("candidate_trial_ids", []))[:25]
            c_matching = c_patient.get("matching_results", {})
            c_aggregation = c_patient.get("aggregation_results", {})
            patient_text = str(queries[patient_id]["text"])

            control_matching = {}
            missing_ids = []
            for trial_id in retrieval_top10:
                existing = c_matching.get(trial_id, {})
                if (
                    isinstance(existing, dict)
                    and existing.get("_meta", {}).get("stage") == "criterion_verified"
                    and (existing.get("inclusion") or existing.get("exclusion"))
                ):
                    control_matching[trial_id] = copy.deepcopy(existing)
                else:
                    missing_ids.append(trial_id)

            def match_missing(trial_id: str) -> tuple[str, dict]:
                trial = copy.deepcopy(trial_info.get(trial_id, {}))
                trial["NCTID"] = trial_id
                result = match_one_trial(
                    trial=trial,
                    patient_text=format_patient_text(patient_text),
                    model_name=MODEL,
                    verbose=False,
                )
                return trial_id, decorate_control_result(result)

            if missing_ids:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(args.workers, len(missing_ids))
                ) as executor:
                    for trial_id, result in executor.map(match_missing, missing_ids):
                        control_matching[trial_id] = result

            control_aggregation = {
                trial_id: copy.deepcopy(c_aggregation[trial_id])
                for trial_id in retrieval_top10
                if trial_id in c_aggregation
            }
            aggregation_missing = [
                trial_id for trial_id in retrieval_top10
                if trial_id not in control_aggregation
            ]
            if aggregation_missing:
                trial_records = []
                for trial_id in aggregation_missing:
                    trial = copy.deepcopy(trial_info.get(trial_id, {}))
                    trial["NCTID"] = trial_id
                    trial_records.append(trial)
                generated = aggregate_for_patient(
                    patient_text=patient_text,
                    matching_results={
                        trial_id: control_matching[trial_id]
                        for trial_id in aggregation_missing
                    },
                    retrieved_trials=trial_records,
                    model_name=MODEL,
                    verbose=False,
                )
                control_aggregation.update(generated)

            ranked = rank_trials_for_patient(
                matching_results=control_matching,
                aggregation_results=control_aggregation,
                retrieval_scores=c_patient.get("retrieval_scores", {}),
                candidate_trial_ids=top25,
                verbose=False,
            )
            b_results[patient_id] = {
                "patient_id": patient_id,
                "candidate_trial_ids": top25,
                "retrieval_scores": c_patient.get("retrieval_scores", {}),
                "matching_results": control_matching,
                "aggregation_results": control_aggregation,
                "ranked_results": ranked,
                "ablation_group": "B_retrieval_top10_criterion",
                "reused_criterion_count": len(retrieval_top10) - len(missing_ids),
                "new_criterion_count": len(missing_ids),
            }
            atomic_save_json(checkpoint_path, b_results)
            print(
                f"[B-control] done {patient_index}/{len(c_results)} {patient_id} "
                f"reused={len(retrieval_top10) - len(missing_ids)} new={len(missing_ids)}",
                flush=True,
            )
        except Exception as exc:
            print(f"[B-control] patient failed {patient_id}: {exc}", flush=True)
            continue

    ranking_report = _evaluate_ranking(b_results, qrels)
    b_output = output_dir / f"{dataset}_B_retrieval_top10_criterion.json"
    atomic_save_json(
        b_output,
        {
            "dataset": dataset,
            "group": "B_retrieval_top10_criterion",
            "num_completed_patients": len(b_results),
            "ranking_evaluation": ranking_report,
            "checkpoint_path": str(checkpoint_path),
        },
    )
    comparison = build_comparison(dataset, c_results, b_results, qrels)
    comparison_path = output_dir / f"{dataset}_A_B_C_comparison.json"
    atomic_save_json(comparison_path, comparison)

    summary_path = output_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    summary[dataset] = comparison
    atomic_save_json(summary_path, summary)
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
