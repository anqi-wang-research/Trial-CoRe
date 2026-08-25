from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path
from statistics import mean

from trialcore.evaluation.module_evaluator import (
    _extract_ranked_list,
    _graded_recall_at_k,
    _load_qrels,
    _ndcg_at_k,
)


METRIC_NAMES = ("NDCG@10", "P@10", "MRR@10", "Recall@10")


def metric_vector(ranked_ids: list[str], qrels: dict[str, float]) -> list[float]:
    top10 = ranked_ids[:10]
    rels = [qrels.get(trial_id, 0.0) for trial_id in top10]
    ndcg = _ndcg_at_k(rels, list(qrels.values()), 10)
    precision = sum(rels) / 20.0
    mrr = next((1.0 / rank for rank, rel in enumerate(rels, 1) if rel >= 1), 0.0)
    recall = _graded_recall_at_k(top10, qrels, 10) or 0.0
    return [ndcg, precision, mrr, recall]


def stage1_ranked_ids(patient: dict) -> list[str]:
    matching = patient.get("matching_results", {})
    rows = []
    for trial_id, result in matching.items():
        meta = result.get("_meta", {}) if isinstance(result, dict) else {}
        score = float(meta.get("pre_rerank_score", 0.0))
        rows.append((str(trial_id), score))
    rows.sort(key=lambda item: (-item[1], item[0]))
    return [trial_id for trial_id, _ in rows]


def full_ranked_ids(patient: dict) -> list[str]:
    return [trial_id for trial_id, _ in _extract_ranked_list(patient)]


def bootstrap_ci(deltas: list[float], seed: int, samples: int = 20000) -> list[float]:
    if not deltas:
        return [0.0, 0.0]
    rng = random.Random(seed)
    count = len(deltas)
    boot = [
        sum(deltas[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    boot.sort()
    return [boot[int(0.025 * samples)], boot[int(0.975 * samples)]]


def evaluate_dataset(dataset: str, result_path: Path, repo_root: Path) -> dict:
    results = json.loads(result_path.read_text(encoding="utf-8"))
    qrels = _load_qrels(str(repo_root / "dataset" / dataset / "qrels" / "test.tsv"))

    stage1_vectors = []
    full_vectors = []
    overlaps = []
    changed = 0
    evaluated_ids = []

    for patient_id, patient_qrels in qrels.items():
        patient = results.get(patient_id)
        if not isinstance(patient, dict):
            continue
        stage1_ids = stage1_ranked_ids(patient)
        full_ids = full_ranked_ids(patient)
        if not stage1_ids or not full_ids:
            continue
        evaluated_ids.append(patient_id)
        stage1_vectors.append(metric_vector(stage1_ids, patient_qrels))
        full_vectors.append(metric_vector(full_ids, patient_qrels))
        stage1_top10 = set(stage1_ids[:10])
        full_top10 = set(full_ids[:10])
        overlaps.append(len(stage1_top10 & full_top10) / 10.0)
        changed += int(stage1_ids[:10] != full_ids[:10])

    metrics = {}
    for index, name in enumerate(METRIC_NAMES):
        stage1_values = [row[index] for row in stage1_vectors]
        full_values = [row[index] for row in full_vectors]
        deltas = [full - stage1 for full, stage1 in zip(full_values, stage1_values)]
        wins = sum(delta > 1e-12 for delta in deltas)
        ties = sum(abs(delta) <= 1e-12 for delta in deltas)
        losses = sum(delta < -1e-12 for delta in deltas)
        metrics[name] = {
            "stage1_only": mean(stage1_values) if stage1_values else 0.0,
            "full_two_stage": mean(full_values) if full_values else 0.0,
            "delta_full_minus_stage1": mean(deltas) if deltas else 0.0,
            "relative_delta_percent": (
                100.0 * mean(deltas) / mean(stage1_values)
                if stage1_values and mean(stage1_values)
                else None
            ),
            "paired_bootstrap_95ci": bootstrap_ci(
                deltas, seed=20260729 + index
            ),
            "win_tie_loss_full_vs_stage1": [wins, ties, losses],
        }

    return {
        "dataset": dataset,
        "result_path": str(result_path),
        "ablation_definition": (
            "Stage-1-only ranks the identical candidate trials by the stored "
            "pre_rerank_score (0.8 trial-level utility + 0.2 normalized retrieval). "
            "The full system adds Top-K criterion verification, aggregation, and final ranking."
        ),
        "num_qrels_patients": len(qrels),
        "num_paired_patients": len(evaluated_ids),
        "paired_patient_ids": evaluated_ids,
        "metrics": metrics,
        "top10_diagnostics": {
            "mean_set_overlap_fraction": mean(overlaps) if overlaps else 0.0,
            "patients_with_changed_order_or_membership": changed,
            "changed_fraction": changed / len(evaluated_ids) if evaluated_ids else 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )

    for dataset in args.datasets:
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
        if not candidates:
            raise FileNotFoundError(f"No full result found for {dataset}: {pattern}")
        report = evaluate_dataset(dataset, candidates[0], repo_root)
        dataset_path = output_dir / f"{dataset}_stage1_ablation.json"
        dataset_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary[dataset] = report
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "num_paired_patients": report["num_paired_patients"],
                    "metrics": report["metrics"],
                    "top10_diagnostics": report["top10_diagnostics"],
                    "output": str(dataset_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
