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
    _graded_recall_at_k,
    _load_qrels,
    _ndcg_at_k,
)
from trialcore.services.aggregation_service import (
    aggregate_for_patient,
)
from trialcore.services.matching_service import (
    _classify_two_stage,
    _criterion_eligibility_features,
    _match_one_trial_trial_level,
    _trial_stage_utility,
    format_patient_text,
    match_one_trial,
)
from trialcore.services.ranking_service import (
    rank_trials_for_patient,
)
from trialcore.services.keyword_service import (
    generate_keywords_for_patient,
    summarize_keyword_result,
)
from trialcore.services.retrieval_service import (
    RetrievalService,
)
from trialcore.utils.result_utils import safe_float


MODEL = "Qwen2.5-14B-Instruct"
TRIAL_TOPS = (10, 25, 50, 100)
CRITERION_TOPS = (5, 10, 20)
METRICS = ("NDCG@10", "P@10", "MRR@10", "Recall@10")


def atomic_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def load_jsonl(path: Path) -> dict[str, dict]:
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                result[str(item["_id"])] = item
    return result


def find_source(results_root: Path, dataset: str) -> Path:
    pattern = str(results_root / f"two_stage_v2_14b_{dataset}" / "patient_level_workflow_full*.json")
    paths = [Path(p) for p in glob.glob(pattern) if not p.endswith("_module_metrics.json")]
    if not paths:
        raise FileNotFoundError(pattern)
    return paths[0]


def trial_only(stage1: dict, score: float) -> dict:
    result = copy.deepcopy(stage1)
    result["_meta"] = {
        "two_stage": True,
        "stage": "trial_only",
        "pre_rerank_score": round(score, 6),
        "eligibility_class": "irrelevant" if result.get("match") == "no" else "unverified",
        "stage1_trial_result": copy.deepcopy(stage1),
    }
    return result


def criterion_verified(stage1: dict, criterion: dict, score: float) -> dict:
    result = copy.deepcopy(criterion)
    features = _criterion_eligibility_features(result)
    meta = result.get("_meta", {}) if isinstance(result.get("_meta"), dict) else {}
    result["match"] = stage1.get("match", "unknown")
    result["confidence"] = stage1.get("confidence", 0.0)
    result["_meta"] = {
        **meta,
        **features,
        "two_stage": True,
        "stage": "criterion_verified",
        "pre_rerank_score": round(score, 6),
        "eligibility_class": _classify_two_stage(stage1, features),
        "stage1_trial_result": copy.deepcopy(stage1),
    }
    return result


def metric_vector(ids: list[str], qrels: dict[str, float]) -> list[float]:
    top = ids[:10]
    rels = [qrels.get(trial_id, 0.0) for trial_id in top]
    return [
        _ndcg_at_k(rels, list(qrels.values()), 10),
        sum(rels) / 20.0,
        next((1.0 / i for i, rel in enumerate(rels, 1) if rel >= 1), 0.0),
        _graded_recall_at_k(top, qrels, 10) or 0.0,
    ]


def bootstrap(values: list[float], seed: int, samples: int = 10000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    draws = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)]
    draws.sort()
    return [draws[int(samples * 0.025)], draws[int(samples * 0.975)]]


def config_key(n: int, k: int) -> str:
    return f"trial{n}_criterion{k}"


def default_configs() -> list[tuple[int, int]]:
    return [(n, k) for n in TRIAL_TOPS for k in CRITERION_TOPS if k <= n]


def select_locked_config(paths: list[str]) -> tuple[int, int]:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    common = set(reports[0]["configs"])
    for report in reports[1:]:
        common &= set(report["configs"])
    if not common:
        raise ValueError("selection summaries have no common configurations")

    def score(key: str) -> tuple[float, float, float]:
        ndcg = mean(r["configs"][key]["metrics"]["NDCG@10"]["mean"] for r in reports)
        mrr = mean(r["configs"][key]["metrics"]["MRR@10"]["mean"] for r in reports)
        cost = mean(r["configs"][key]["criterion_top_k"] for r in reports)
        return ndcg, mrr, -cost

    best = max(sorted(common), key=score)
    fields = reports[0]["configs"][best]
    return int(fields["trial_top_n"]), int(fields["criterion_top_k"])


def summarize(dataset: str, completed: dict, configs: list[tuple[int, int]], qrels: dict) -> dict:
    vectors: dict[str, list[list[float]]] = {config_key(*cfg): [] for cfg in configs}
    paired_ids = []
    for patient_id, patient_qrels in qrels.items():
        patient = completed.get(patient_id)
        if not isinstance(patient, dict):
            continue
        combo_results = patient.get("ranked_by_config", {})
        if not all(config_key(*cfg) in combo_results for cfg in configs):
            continue
        paired_ids.append(patient_id)
        for cfg in configs:
            key = config_key(*cfg)
            ranked = combo_results[key]
            ids = [str(row.get("trial_id")) for row in ranked if isinstance(row, dict)]
            vectors[key].append(metric_vector(ids, patient_qrels))

    output = {
        "dataset": dataset,
        "num_paired_patients": len(paired_ids),
        "paired_patient_ids": paired_ids,
        "selection_policy": "maximize NDCG@10, tie-break MRR@10 then smaller Criterion Top-K",
        "configs": {},
    }
    for cfg in configs:
        key = config_key(*cfg)
        output["configs"][key] = {
            "trial_top_n": cfg[0],
            "criterion_top_k": cfg[1],
            "metrics": {},
        }
        for idx, metric in enumerate(METRICS):
            vals = [row[idx] for row in vectors[key]]
            output["configs"][key]["metrics"][metric] = {
                "mean": mean(vals) if vals else 0.0,
                "bootstrap_95ci": bootstrap(vals, 20260729 + idx + cfg[0] * 10 + cfg[1]),
            }
    if output["configs"]:
        output["best_config"] = max(
            output["configs"],
            key=lambda key: (
                output["configs"][key]["metrics"]["NDCG@10"]["mean"],
                output["configs"][key]["metrics"]["MRR@10"]["mean"],
                -output["configs"][key]["criterion_top_k"],
            ),
        )
    return output


def main() -> None:
    global MODEL, TRIAL_TOPS, CRITERION_TOPS
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--selection-summaries", nargs="*", default=[])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--trial-tops", nargs="+", type=int, default=list(TRIAL_TOPS))
    parser.add_argument("--criterion-tops", nargs="+", type=int, default=list(CRITERION_TOPS))
    parser.add_argument("--regenerate-retrieval", action="store_true")
    args = parser.parse_args()

    MODEL = args.model
    TRIAL_TOPS = tuple(sorted(set(args.trial_tops)))
    CRITERION_TOPS = tuple(sorted(set(args.criterion_tops)))
    repo = Path(args.repo_root)
    output = Path(args.output_dir)
    source_path = find_source(Path(args.results_root), args.dataset)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    queries = load_jsonl(repo / "dataset" / args.dataset / "queries.jsonl")
    trial_info = json.loads((repo / "dataset" / "trial_info.json").read_text(encoding="utf-8"))
    qrels = _load_qrels(str(repo / "dataset" / args.dataset / "qrels" / "test.tsv"))
    configs = (
        [select_locked_config(args.selection_summaries)]
        if args.selection_summaries
        else default_configs()
    )
    max_n = max(n for n, _ in configs)
    retrieval_cache_path = output / "retrieval_cache" / f"{args.dataset}.json"
    retrieval_cache = (
        json.loads(retrieval_cache_path.read_text(encoding="utf-8"))
        if retrieval_cache_path.exists()
        else {}
    )
    retrieval_service = (
        RetrievalService(corpus=args.dataset, verbose=False)
        if args.regenerate_retrieval
        else None
    )

    checkpoint_path = output / "checkpoints" / f"{args.dataset}.json"
    failures_path = output / "failures" / f"{args.dataset}.json"
    completed = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
    failures = json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else {}

    patient_items = queries.items() if args.regenerate_retrieval else source.items()
    for patient_index, (patient_id, source_item) in enumerate(patient_items, 1):
        if patient_id in completed and all(
            config_key(*cfg) in completed[patient_id].get("ranked_by_config", {})
            for cfg in configs
        ):
            print(f"[grid] skip completed {patient_id}", flush=True)
            continue
        if patient_id not in queries:
            print(f"[grid] skip missing query {patient_id}", flush=True)
            continue
        try:
            patient_text = str(queries[patient_id]["text"])
            formatted = format_patient_text(patient_text)
            if args.regenerate_retrieval:
                if patient_id not in retrieval_cache:
                    keyword_raw = generate_keywords_for_patient(
                        patient_text=patient_text,
                        model_name=MODEL,
                        verbose=False,
                    )
                    keyword = summarize_keyword_result(keyword_raw, patient_text)
                    retrieval_raw = retrieval_service.retrieve_for_patient(
                        conditions=keyword.get("keyword_conditions", []),
                        top_n=max_n,
                        eval_top_n=500,
                        k=20,
                        bm25_wt=1,
                        medcpt_wt=1,
                    )
                    retrieval_cache[patient_id] = {
                        "patient_id": patient_id,
                        "keyword_summary": keyword.get("keyword_summary", ""),
                        "keyword_conditions": keyword.get("keyword_conditions", []),
                        "retrieved_trial_ids": retrieval_raw.get("trial_ids", []),
                        "candidate_trial_ids": retrieval_raw.get("candidate_trial_ids", []),
                        "retrieval_scores": retrieval_raw.get("scores", {}),
                        "diagnostics": retrieval_raw.get("diagnostics", {}),
                        "model": MODEL,
                    }
                    atomic_save(retrieval_cache_path, retrieval_cache)
                    print(f"[retrieval] generated {patient_id}", flush=True)
                base = retrieval_cache[patient_id]
            else:
                base = source_item
            retrieval_ids = [str(x) for x in base.get("retrieved_trial_ids", [])][:max_n]
            if len(retrieval_ids) < max_n:
                retrieval_ids = [str(x) for x in base.get("candidate_trial_ids", [])][:max_n]
            if len(retrieval_ids) < max_n:
                raise ValueError(f"only {len(retrieval_ids)} retrieval candidates, need {max_n}")
            retrieval_scores = base.get("retrieval_scores", {})
            existing_matching = (
                {} if args.regenerate_retrieval else base.get("matching_results", {})
            )
            existing_aggregation = (
                {} if args.regenerate_retrieval else base.get("aggregation_results", {})
            )

            stage1 = {}
            criterion = {}
            agg_trial = {}
            agg_criterion = {}
            for trial_id, item in existing_matching.items():
                if trial_id not in retrieval_ids or not isinstance(item, dict):
                    continue
                meta = item.get("_meta", {}) if isinstance(item.get("_meta"), dict) else {}
                snapshot = meta.get("stage1_trial_result")
                if isinstance(snapshot, dict):
                    stage1[trial_id] = copy.deepcopy(snapshot)
                elif "match" in item:
                    stage1[trial_id] = {
                        "match": item.get("match", "unknown"),
                        "confidence": item.get("confidence", 0.0),
                    }
                if meta.get("stage") == "criterion_verified":
                    criterion[trial_id] = copy.deepcopy(item)
                    if trial_id in existing_aggregation:
                        agg_criterion[trial_id] = copy.deepcopy(existing_aggregation[trial_id])
                elif meta.get("stage") == "trial_only" and trial_id in existing_aggregation:
                    agg_trial[trial_id] = copy.deepcopy(existing_aggregation[trial_id])

            missing_stage1 = [trial_id for trial_id in retrieval_ids if trial_id not in stage1]

            def run_stage1(trial_id: str) -> tuple[str, dict]:
                trial = copy.deepcopy(trial_info[trial_id])
                trial["NCTID"] = trial_id
                return trial_id, _match_one_trial_trial_level(trial, formatted, MODEL, False)

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(args.workers, max(1, len(missing_stage1)))
            ) as executor:
                for trial_id, result in executor.map(run_stage1, missing_stage1):
                    stage1[trial_id] = result

            max_retrieval = max(
                [abs(safe_float(value, 0.0)) for value in retrieval_scores.values()] or [0.0]
            )

            def pre_score(trial_id: str) -> float:
                retrieval = safe_float(retrieval_scores.get(trial_id, 0.0), 0.0)
                retrieval_utility = retrieval / max_retrieval if max_retrieval else 0.0
                return 0.8 * _trial_stage_utility(stage1[trial_id]) + 0.2 * retrieval_utility

            ordered_by_n = {}
            verify_union = set()
            for n, k in configs:
                ordered = sorted(retrieval_ids[:n], key=lambda tid: (-pre_score(tid), tid))
                ordered_by_n[n] = ordered
                verify_union.update(ordered[:k])

            missing_criterion = [trial_id for trial_id in sorted(verify_union) if trial_id not in criterion]

            def run_criterion(trial_id: str) -> tuple[str, dict]:
                trial = copy.deepcopy(trial_info[trial_id])
                trial["NCTID"] = trial_id
                return trial_id, match_one_trial(trial, formatted, MODEL, False)

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(args.workers, max(1, len(missing_criterion)))
            ) as executor:
                for trial_id, result in executor.map(run_criterion, missing_criterion):
                    criterion[trial_id] = result

            trial_objects = {}
            for trial_id in retrieval_ids:
                trial_objects[trial_id] = copy.deepcopy(trial_info[trial_id])
                trial_objects[trial_id]["NCTID"] = trial_id

            missing_trial_agg = [trial_id for trial_id in retrieval_ids if trial_id not in agg_trial]
            if missing_trial_agg:
                generated = aggregate_for_patient(
                    patient_text,
                    {tid: trial_only(stage1[tid], pre_score(tid)) for tid in missing_trial_agg},
                    [trial_objects[tid] for tid in missing_trial_agg],
                    MODEL,
                    False,
                )
                agg_trial.update(generated)

            missing_criterion_agg = [trial_id for trial_id in sorted(verify_union) if trial_id not in agg_criterion]
            if missing_criterion_agg:
                generated = aggregate_for_patient(
                    patient_text,
                    {
                        tid: criterion_verified(stage1[tid], criterion[tid], pre_score(tid))
                        for tid in missing_criterion_agg
                    },
                    [trial_objects[tid] for tid in missing_criterion_agg],
                    MODEL,
                    False,
                )
                agg_criterion.update(generated)

            ranked_by_config = {}
            for n, k in configs:
                ordered = ordered_by_n[n]
                verified = set(ordered[:k])
                matching = {}
                aggregation = {}
                for trial_id in retrieval_ids[:n]:
                    if trial_id in verified:
                        matching[trial_id] = criterion_verified(
                            stage1[trial_id], criterion[trial_id], pre_score(trial_id)
                        )
                        aggregation[trial_id] = agg_criterion.get(trial_id, {})
                    else:
                        matching[trial_id] = trial_only(stage1[trial_id], pre_score(trial_id))
                        aggregation[trial_id] = agg_trial.get(trial_id, {})
                ranked_by_config[config_key(n, k)] = rank_trials_for_patient(
                    matching,
                    aggregation,
                    retrieval_scores,
                    retrieval_ids[:n],
                    False,
                )

            completed[patient_id] = {
                "patient_id": patient_id,
                "ranked_by_config": ranked_by_config,
                "new_trial_calls": len(missing_stage1),
                "new_criterion_calls": len(missing_criterion),
                "configs": [config_key(*cfg) for cfg in configs],
            }
            failures.pop(patient_id, None)
            atomic_save(checkpoint_path, completed)
            atomic_save(failures_path, failures)
            print(
                f"[grid] done {patient_index}/{len(source)} {patient_id} "
                f"trial_new={len(missing_stage1)} criterion_new={len(missing_criterion)}",
                flush=True,
            )
        except Exception as exc:
            failures[patient_id] = {"patient_id": patient_id, "error": repr(exc)}
            atomic_save(failures_path, failures)
            print(f"[grid] patient failed {patient_id}: {exc}", flush=True)

    report = summarize(args.dataset, completed, configs, qrels)
    report.update(
        {
            "source_result": str(source_path),
            "grid": {"trial_top_n": list(TRIAL_TOPS), "criterion_top_k": list(CRITERION_TOPS)},
            "locked_from": args.selection_summaries,
            "model": MODEL,
            "retrieval_regenerated_with_model": bool(args.regenerate_retrieval),
            "retrieval_cache": str(retrieval_cache_path) if args.regenerate_retrieval else None,
            "checkpoint": str(checkpoint_path),
            "failure_count": len(failures),
        }
    )
    report_path = output / f"{args.dataset}_summary.json"
    atomic_save(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
