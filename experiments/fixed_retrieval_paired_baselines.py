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
    _extract_ranked_list,
    _graded_recall_at_k,
    _load_qrels,
    _ndcg_at_k,
)
from trialcore.services.aggregation_service import (
    aggregate_for_patient,
)
from trialcore.services.matching_service import (
    format_patient_text,
    match_one_trial,
)
from trialcore.services.ranking_service import (
    rank_trials_for_patient,
)


METRIC_NAMES = ("NDCG@10", "P@10", "MRR@10", "Recall@10")
GROUP_NAMES = (
    "R_retrieval_only",
    "S_single_stage_criterion",
    "A_stage1_reranker",
    "C_full_two_stage",
)


def atomic_save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def load_jsonl(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                rows[str(item["_id"])] = item
    return rows


def find_full_two_stage_result(results_root: Path, dataset: str) -> Path:
    pattern = str(
        results_root
        / f"two_stage_v2_14b_{dataset}"
        / "patient_level_workflow_full*.json"
    )
    candidates = [
        Path(path)
        for path in glob.glob(pattern)
        if not path.endswith("_module_metrics.json")
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one full two-stage result for {dataset}; "
            f"found {len(candidates)}: {candidates}"
        )
    return candidates[0]


def stage1_ranked_ids(patient: dict) -> list[str]:
    rows: list[tuple[str, float]] = []
    matching_results = patient.get("matching_results", {})
    for trial_id in patient.get("candidate_trial_ids", [])[:25]:
        result = matching_results.get(trial_id, {})
        meta = result.get("_meta", {}) if isinstance(result, dict) else {}
        rows.append((str(trial_id), float(meta.get("pre_rerank_score", 0.0))))
    rows.sort(key=lambda row: (-row[1], row[0]))
    return [trial_id for trial_id, _ in rows]


def metric_vector(ranked_ids: list[str], qrels: dict[str, float]) -> list[float]:
    top10 = ranked_ids[:10]
    relevance = [qrels.get(trial_id, 0.0) for trial_id in top10]
    return [
        _ndcg_at_k(relevance, list(qrels.values()), 10),
        sum(relevance) / 20.0,
        next(
            (
                1.0 / rank
                for rank, rel in enumerate(relevance, start=1)
                if rel >= 1
            ),
            0.0,
        ),
        _graded_recall_at_k(top10, qrels, 10) or 0.0,
    ]


def bootstrap_ci(
    deltas: list[float],
    seed: int,
    samples: int,
) -> list[float]:
    if not deltas:
        return [0.0, 0.0]
    rng = random.Random(seed)
    count = len(deltas)
    bootstrap_means = [
        sum(deltas[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    bootstrap_means.sort()
    return [
        bootstrap_means[int(samples * 0.025)],
        bootstrap_means[int(samples * 0.975)],
    ]


def run_single_stage_patient(
    patient_id: str,
    cached_patient: dict,
    patient_text: str,
    trial_info: dict[str, dict],
    model: str,
    workers: int,
) -> dict:
    candidate_trial_ids = [
        str(trial_id)
        for trial_id in cached_patient.get("candidate_trial_ids", [])[:25]
    ]
    if len(candidate_trial_ids) != 25:
        raise ValueError(
            f"{patient_id}: expected fixed Top-25 candidates, "
            f"found {len(candidate_trial_ids)}"
        )

    formatted_patient = format_patient_text(patient_text)

    def match_trial(trial_id: str) -> tuple[str, dict]:
        trial = copy.deepcopy(trial_info.get(trial_id, {}))
        if not trial:
            raise KeyError(f"{patient_id}: trial not found: {trial_id}")
        trial["NCTID"] = trial_id
        result = match_one_trial(
            trial=trial,
            patient_text=formatted_patient,
            model_name=model,
            verbose=False,
        )
        if not isinstance(result, dict) or result.get("matching_error"):
            raise RuntimeError(
                f"{patient_id}: invalid criterion result for {trial_id}: {result}"
            )
        return trial_id, result

    matching_results: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(max(1, workers), len(candidate_trial_ids))
    ) as executor:
        for trial_id, result in executor.map(match_trial, candidate_trial_ids):
            matching_results[trial_id] = result

    retrieved_trials = []
    for trial_id in candidate_trial_ids:
        trial = copy.deepcopy(trial_info[trial_id])
        trial["NCTID"] = trial_id
        retrieved_trials.append(trial)

    aggregation_results = aggregate_for_patient(
        patient_text=patient_text,
        matching_results=matching_results,
        retrieved_trials=retrieved_trials,
        model_name=model,
        verbose=False,
    )
    aggregation_errors = [
        trial_id
        for trial_id, result in aggregation_results.items()
        if not isinstance(result, dict) or result.get("aggregation_error")
    ]
    if aggregation_errors:
        raise RuntimeError(
            f"{patient_id}: aggregation failed for {aggregation_errors}"
        )
    if len(aggregation_results) != len(candidate_trial_ids):
        raise RuntimeError(
            f"{patient_id}: expected {len(candidate_trial_ids)} aggregation "
            f"results, found {len(aggregation_results)}"
        )

    ranked_results = rank_trials_for_patient(
        matching_results=matching_results,
        aggregation_results=aggregation_results,
        retrieval_scores=cached_patient.get("retrieval_scores", {}),
        candidate_trial_ids=candidate_trial_ids,
        verbose=False,
    )
    return {
        "patient_id": patient_id,
        "candidate_trial_ids": candidate_trial_ids,
        "retrieval_scores": cached_patient.get("retrieval_scores", {}),
        "matching_results": matching_results,
        "aggregation_results": aggregation_results,
        "ranked_results": ranked_results,
        "baseline_group": "S_single_stage_criterion",
        "fixed_cache_source": "C_full_two_stage",
    }


def build_report(
    dataset: str,
    cached_results: dict[str, dict],
    single_stage_results: dict[str, dict],
    qrels: dict[str, dict[str, float]],
    bootstrap_samples: int,
    cache_path: Path,
    checkpoint_path: Path,
) -> dict:
    patient_ids = list(qrels)
    per_group: dict[str, list[list[float]]] = {
        group: [] for group in GROUP_NAMES
    }

    for patient_id in patient_ids:
        cached_patient = cached_results.get(patient_id, {})
        single_stage_patient = single_stage_results.get(patient_id, {})

        retrieval_ids = [
            str(trial_id)
            for trial_id in cached_patient.get("candidate_trial_ids", [])[:25]
        ]
        stage1_ids = stage1_ranked_ids(cached_patient)
        single_stage_ids = [
            trial_id
            for trial_id, _ in _extract_ranked_list(single_stage_patient)
        ]
        full_ids = [
            trial_id for trial_id, _ in _extract_ranked_list(cached_patient)
        ]

        rankings = {
            "R_retrieval_only": retrieval_ids,
            "S_single_stage_criterion": single_stage_ids,
            "A_stage1_reranker": stage1_ids,
            "C_full_two_stage": full_ids,
        }
        missing = [group for group, ids in rankings.items() if not ids]
        if missing:
            raise RuntimeError(
                f"{dataset}/{patient_id}: missing rankings for {missing}"
            )
        for group, ranked_ids in rankings.items():
            per_group[group].append(metric_vector(ranked_ids, qrels[patient_id]))

    metric_report: dict[str, dict] = {}
    for metric_index, metric_name in enumerate(METRIC_NAMES):
        values = {
            group: [row[metric_index] for row in vectors]
            for group, vectors in per_group.items()
        }
        full_values = values["C_full_two_stage"]
        comparisons = {}
        for comparison_index, baseline in enumerate(GROUP_NAMES[:-1]):
            baseline_values = values[baseline]
            deltas = [
                full - base
                for full, base in zip(full_values, baseline_values)
            ]
            comparisons[f"C_minus_{baseline}"] = {
                "absolute_delta": mean(deltas),
                "relative_delta_percent": (
                    100.0 * mean(deltas) / mean(baseline_values)
                    if mean(baseline_values)
                    else None
                ),
                "paired_bootstrap_95ci": bootstrap_ci(
                    deltas,
                    seed=20260729
                    + metric_index * 100
                    + comparison_index,
                    samples=bootstrap_samples,
                ),
                "win_tie_loss": [
                    sum(delta > 1e-12 for delta in deltas),
                    sum(abs(delta) <= 1e-12 for delta in deltas),
                    sum(delta < -1e-12 for delta in deltas),
                ],
            }
        metric_report[metric_name] = {
            "group_means": {
                group: mean(group_values)
                for group, group_values in values.items()
            },
            "full_two_stage_comparisons": comparisons,
        }

    candidate_mismatches = []
    for patient_id in patient_ids:
        cached_ids = cached_results[patient_id]["candidate_trial_ids"][:25]
        single_ids = single_stage_results[patient_id]["candidate_trial_ids"][:25]
        if cached_ids != single_ids:
            candidate_mismatches.append(patient_id)

    return {
        "dataset": dataset,
        "model": "Qwen2.5-14B-Instruct",
        "num_qrels_patients": len(qrels),
        "num_paired_patients": len(patient_ids),
        "paired_patient_ids": patient_ids,
        "groups": {
            "R_retrieval_only": "Fixed cached retrieval Top-25 order",
            "S_single_stage_criterion": (
                "Fixed cached retrieval Top-25 -> criterion matching for all "
                "25 -> aggregation -> rank"
            ),
            "A_stage1_reranker": (
                "Fixed cached retrieval Top-25 -> trial-level matching -> "
                "pre-rerank"
            ),
            "C_full_two_stage": (
                "Fixed cached retrieval Top-25 -> trial-level rerank Top-10 -> "
                "criterion verification -> aggregation -> final rank"
            ),
        },
        "evaluation_contract": {
            "cutoff": 10,
            "unjudged_relevance": 0.0,
            "filter_unjudged_before_cutoff": False,
            "idcg_scope": "full_patient_qrels",
            "missing_patient_policy": "zero",
            "paired_bootstrap_samples": bootstrap_samples,
        },
        "cache_integrity": {
            "source_result": str(cache_path),
            "single_stage_checkpoint": str(checkpoint_path),
            "top_k": 25,
            "candidate_mismatch_count": len(candidate_mismatches),
            "candidate_mismatch_patient_ids": candidate_mismatches,
        },
        "metrics": metric_report,
    }


def evaluate_dataset(
    dataset: str,
    repo_root: Path,
    results_root: Path,
    output_dir: Path,
    model: str,
    workers: int,
    bootstrap_samples: int,
    max_passes: int,
    max_patients: int | None,
) -> dict:
    cache_path = find_full_two_stage_result(results_root, dataset)
    cached_results = json.loads(cache_path.read_text(encoding="utf-8"))
    queries = load_jsonl(repo_root / "dataset" / dataset / "queries.jsonl")
    trial_info = json.loads(
        (repo_root / "dataset" / "trial_info.json").read_text(encoding="utf-8")
    )
    qrels = _load_qrels(
        str(repo_root / "dataset" / dataset / "qrels" / "test.tsv")
    )
    target_patient_ids = list(qrels)
    if max_patients is not None:
        target_patient_ids = target_patient_ids[:max_patients]
        qrels = {patient_id: qrels[patient_id] for patient_id in target_patient_ids}

    checkpoint_path = (
        output_dir / "checkpoints" / f"{dataset}_single_stage_results.json"
    )
    single_stage_results = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.exists()
        else {}
    )

    for pass_number in range(1, max_passes + 1):
        incomplete = [
            patient_id
            for patient_id in target_patient_ids
            if patient_id not in single_stage_results
            or not single_stage_results[patient_id].get("ranked_results")
        ]
        if not incomplete:
            break
        print(
            f"[paired] dataset={dataset} pass={pass_number}/{max_passes} "
            f"incomplete={len(incomplete)}",
            flush=True,
        )
        for patient_index, patient_id in enumerate(incomplete, start=1):
            try:
                cached_patient = cached_results.get(patient_id)
                query = queries.get(patient_id)
                if not isinstance(cached_patient, dict):
                    raise KeyError(f"missing cached patient: {patient_id}")
                if not isinstance(query, dict):
                    raise KeyError(f"missing query: {patient_id}")
                result = run_single_stage_patient(
                    patient_id=patient_id,
                    cached_patient=cached_patient,
                    patient_text=str(query["text"]),
                    trial_info=trial_info,
                    model=model,
                    workers=workers,
                )
                single_stage_results[patient_id] = result
                atomic_save_json(checkpoint_path, single_stage_results)
                print(
                    f"[paired] dataset={dataset} pass={pass_number} "
                    f"done={patient_index}/{len(incomplete)} "
                    f"patient={patient_id}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[paired] dataset={dataset} patient={patient_id} "
                    f"failed={type(exc).__name__}: {exc}",
                    flush=True,
                )

    incomplete = [
        patient_id
        for patient_id in target_patient_ids
        if patient_id not in single_stage_results
        or not single_stage_results[patient_id].get("ranked_results")
    ]
    if incomplete:
        raise RuntimeError(
            f"{dataset}: incomplete after {max_passes} passes: {incomplete}"
        )

    report = build_report(
        dataset=dataset,
        cached_results=cached_results,
        single_stage_results=single_stage_results,
        qrels=qrels,
        bootstrap_samples=bootstrap_samples,
        cache_path=cache_path,
        checkpoint_path=checkpoint_path,
    )
    output_path = output_dir / f"{dataset}_paired_baselines.json"
    atomic_save_json(output_path, report)
    print(
        f"[paired] dataset={dataset} complete output={output_path}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen2.5-14B-Instruct")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--max-passes", type=int, default=5)
    parser.add_argument("--max-patients", type=int)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_root = Path(args.results_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["TRIALCORE_PLANNER_MATCHING_BACKEND"] = "criterion"
    os.environ["TRIALCORE_PLANNER_CRITERION_PATH_SAMPLES"] = "1"
    os.environ["TRIALCORE_PLANNER_CRITERION_ENABLE_RETRY"] = "1"
    os.environ["TRIALCORE_PLANNER_WRITE_CRITERION_TRAJECTORIES"] = "0"
    os.environ["TRIALCORE_PLANNER_KEEP_CRITERION_DETAILS"] = "0"

    summary_path = output_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    for dataset in args.datasets:
        report = evaluate_dataset(
            dataset=dataset,
            repo_root=repo_root,
            results_root=results_root,
            output_dir=output_dir,
            model=args.model,
            workers=args.workers,
            bootstrap_samples=args.bootstrap_samples,
            max_passes=args.max_passes,
            max_patients=args.max_patients,
        )
        summary[dataset] = report
        atomic_save_json(summary_path, summary)
    print(f"[paired] all datasets complete summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
