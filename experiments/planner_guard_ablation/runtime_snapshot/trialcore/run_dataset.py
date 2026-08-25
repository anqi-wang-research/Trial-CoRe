from __future__ import annotations

import argparse
import json
import os
import traceback
from copy import deepcopy
from pathlib import Path

from trialcore.evaluation.module_evaluator import evaluate_and_save_workflow_results
from trialcore.evaluation.offline_evaluator import OfflineEvaluator
from trialcore.graph import build_graph
from trialcore.workflow_logging.trajectory_logger import TrajectoryLogger
from trialcore.planner.llm_client import OpenAIPlannerClient
from trialcore.planner.router import PlannerRouter, VALID_PLANNER_POLICIES
from trialcore.services.retrieval_service import RetrievalService
from trialcore.utils.config_utils import require_openai_compatible_config
from trialcore.utils.io_utils import save_json
from trialcore.utils.openai_compatible_client import (
    list_models_best_effort,
    provider_label,
)


VALID_MODES = ["baseline", "planner"]
VALID_PLANNER_POLICIES_LIST = sorted(VALID_PLANNER_POLICIES)


def _metrics_path_from_result_path(result_path: str) -> str:
    result_file = Path(result_path)
    return str(result_file.with_name(result_file.stem + "_module_metrics.json"))


def _prewarm_llm(model_name: str) -> None:
    base_url, _ = require_openai_compatible_config()
    label = provider_label()
    print(f"[run_dataset] checking LLM endpoint provider={label} base_url={base_url}...", flush=True)
    try:
        model_names = list_models_best_effort()
        if model_names:
            if model_name not in model_names and (model_name + ":latest") not in model_names:
                print(f"WARNING: Model '{model_name}' not found in remote model list. Available: {model_names}", flush=True)
            else:
                print(f"[run_dataset] target model '{model_name}' found in model list.", flush=True)
        else:
            print("[run_dataset] model list unavailable; skipping model existence preflight.", flush=True)
        print("[run_dataset] LLM endpoint configuration verified.", flush=True)
    except Exception as e:
        print(f"CRITICAL: Failed to verify LLM endpoint at {base_url}. Error: {e}", flush=True)
        raise ConnectionError(f"LLM endpoint verification failed: {e}")


def _print_module_metric_snapshot(report: dict) -> None:
    if not isinstance(report, dict) or not report.get("evaluation_available"):
        print("[run_dataset] module evaluation unavailable.", flush=True)
        return

    retrieval_eval = report.get("retrieval_evaluation", {})
    matching_eval = report.get("matching_evaluation", {})
    ranking_eval = report.get("ranking_evaluation", {})

    retrieval_r500 = retrieval_eval.get("metrics@500", {}).get("Recall@500")
    matching_f1 = matching_eval.get("binary_metrics_micro", {}).get("f1")
    ranking_ndcg10 = ranking_eval.get("metrics@10", {}).get("NDCG@10")

    print(
        (
            "[run_dataset] module metrics snapshot: "
            f"Retrieval Recall@500={retrieval_r500 if retrieval_r500 is not None else 'NA'} | "
            f"Matching micro-F1={matching_f1 if matching_f1 is not None else 'NA'} | "
            f"Ranking NDCG@10={ranking_ndcg10 if ranking_ndcg10 is not None else 'NA'}"
        ),
        flush=True,
    )


def is_patient_completed(patient_result: dict) -> bool:
    if not isinstance(patient_result, dict):
        return False
    if patient_result.get("ranked_results", None) is None:
        return False
    if "matching_results" not in patient_result:
        return False
    if "aggregation_results" not in patient_result:
        return False
    return True


def _build_router(
    mode: str,
    planner_policy: str,
    planner_model: str | None,
    planner_timeout: float,
    planner_enabled: bool = True,
    guard_rules_enabled: bool = True,
) -> PlannerRouter | None:
    if mode != "planner":
        return None
    planner_policy = (planner_policy or "rule").strip().lower()
    llm_client = None
    if planner_policy in {"hybrid", "llm"}:
        model_name = planner_model
        if not model_name:
            raise ValueError("planner mode with hybrid/llm policy requires --planner-model or a defaulted planner model")
        llm_client = OpenAIPlannerClient(model_name=model_name)
    return PlannerRouter(
        policy=planner_policy,
        llm_client=llm_client,
        max_retry=2,
        llm_timeout=planner_timeout,
        planner_enabled=planner_enabled,
        guard_rules_enabled=guard_rules_enabled,
    )


def _configure_runtime_env(
    matching_backend: str,
    criterion_path_samples: int,
    criterion_enable_retry: bool,
    write_criterion_trajectories: bool,
    max_criteria_per_trial: int,
    disable_criterion_early_stop: bool,
    aggregation_strategy: str = "llm_direct_trial_score",
) -> None:
    os.environ["TRIALCORE_PLANNER_MATCHING_BACKEND"] = matching_backend
    os.environ["TRIALCORE_PLANNER_CRITERION_PATH_SAMPLES"] = str(max(1, int(criterion_path_samples)))
    os.environ["TRIALCORE_PLANNER_CRITERION_ENABLE_RETRY"] = "1" if criterion_enable_retry else "0"
    os.environ["TRIALCORE_PLANNER_WRITE_CRITERION_TRAJECTORIES"] = "1" if write_criterion_trajectories else "0"
    os.environ["TRIALCORE_PLANNER_MAX_CRITERIA_PER_TRIAL"] = str(max(0, int(max_criteria_per_trial)))
    os.environ["TRIALCORE_PLANNER_EARLY_STOP_ON_EXCLUSION"] = "0" if disable_criterion_early_stop else "1"
    os.environ["TRIALCORE_AGGREGATION_STRATEGY"] = aggregation_strategy
    os.environ["TRIALCORE_RETRIEVAL_ONLY"] = "1" if aggregation_strategy == "retrieval_only" else "0"


def _compact_matching_results(matching_results: dict) -> dict:
    if not isinstance(matching_results, dict):
        return matching_results

    compact = {}
    for trial_id, item in matching_results.items():
        if not isinstance(item, dict):
            compact[trial_id] = item
            continue

        if "_meta" not in item:
            compact[trial_id] = item
            continue

        meta = dict(item.get("_meta", {}))
        criterion_results = meta.pop("criterion_results", [])
        dropped_count = len(criterion_results) if isinstance(criterion_results, list) else 0

        compact[trial_id] = {
            "match": item.get("match", "unknown"),
            "confidence": item.get("confidence", meta.get("matching_confidence", 0.0)),
            "inclusion": item.get("inclusion", {}),
            "exclusion": item.get("exclusion", {}),
            "_meta": {
                **meta,
                "criterion_results_dropped": dropped_count,
            },
        }
    return compact


def _compact_patient_output(output: dict) -> dict:
    if not isinstance(output, dict):
        return output

    obj = deepcopy(output)

    # Retain retrieved_trial_ids / candidate_trial_ids for evaluation and debugging.
    if "retrieved_trials" in obj:
        obj.pop("retrieved_trials", None)

    if "matching_results" in obj:
        obj["matching_results"] = _compact_matching_results(obj["matching_results"])

    if isinstance(obj.get("logs"), list) and len(obj["logs"]) > 200:
        obj["logs"] = obj["logs"][-200:]

    if isinstance(obj.get("warnings"), list) and len(obj["warnings"]) > 200:
        obj["warnings"] = obj["warnings"][-200:]

    if isinstance(obj.get("errors"), list) and len(obj["errors"]) > 200:
        obj["errors"] = obj["errors"][-200:]

    return obj


def _build_init_state(
    patient_id: str,
    patient_text: str,
    corpus: str,
    keyword_model: str,
    matching_model: str,
    aggregation_model: str,
    planner_policy: str,
    planner_model: str | None,
    mode: str,
    retrieval_k: int,
    bm25_wt: int,
    medcpt_wt: int,
    top_n: int,
    retrieval_eval_top_n: int,
) -> dict:
    return {
        "patient_id": patient_id,
        "patient_text": patient_text,
        "corpus": corpus,
        "keyword_model": keyword_model,
        "matching_model": matching_model,
        "aggregation_model": aggregation_model,
        "planner_policy": planner_policy,
        "planner_model": planner_model,
        "retrieval_k": retrieval_k,
        "bm25_wt": bm25_wt,
        "medcpt_wt": medcpt_wt,
        "top_n": top_n,  # downstream shortlist
        "retrieval_eval_top_n": retrieval_eval_top_n,  # retrieval-only eval depth
        "mode": mode,
        "current_step": "init",
        "current_action": "keyword",
        "retry_count": 0,
        "missing_info_request_emitted": False,
        "action_path": [],
        "service_results": {},
        "logs": [],
        "warnings": [],
        "errors": [],
    }


def _append_modular_results(patient_id: str, patient_output: dict, modular_paths: dict[str, str]):
    """
    Save intermediate results for each module into separate JSONL files for evaluation.
    """
    import json
    
    # 1. Keyword
    if "keyword_summary" in patient_output or "keyword_conditions" in patient_output:
        with open(modular_paths["keyword"], "a", encoding="utf-8") as f:
            record = {
                "patient_id": patient_id,
                "summary": patient_output.get("keyword_summary"),
                "conditions": patient_output.get("keyword_conditions")
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            
    # 2. Retrieval
    if "retrieved_trial_ids" in patient_output:
        with open(modular_paths["retrieval"], "a", encoding="utf-8") as f:
            record = {
                "patient_id": patient_id,
                "retrieved_trial_ids": patient_output.get("retrieved_trial_ids"),
                "retrieval_scores": patient_output.get("retrieval_scores")
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            
    # 3. Aggregation (Matching is handled inside matching_service.py)
    if "aggregation_results" in patient_output and patient_output["aggregation_results"]:
        with open(modular_paths["aggregation"], "a", encoding="utf-8") as f:
            record = {
                "patient_id": patient_id,
                "aggregation_results": patient_output.get("aggregation_results")
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            
    # 4. Ranking
    if "ranked_results" in patient_output:
        with open(modular_paths["ranking"], "a", encoding="utf-8") as f:
            record = {
                "patient_id": patient_id,
                "ranked_results": patient_output.get("ranked_results")
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_dataset(
    corpus: str,
    keyword_model: str,
    matching_model: str,
    aggregation_model: str,
    mode: str = "baseline",
    planner_policy: str = "rule",
    planner_model: str | None = None,
    planner_timeout: float = 10.0,
    trajectory_log_path: str | None = None,
    top_n: int = 10,
    retrieval_eval_top_n: int = 500,
    retrieval_k: int = 20,
    bm25_wt: int = 1,
    medcpt_wt: int = 1,
    save_every: int = 1,
    eval_every: int = 0,
    compact_output: bool = True,
    matching_backend: str = "trial",
    criterion_path_samples: int = 1,
    criterion_enable_retry: bool = True,
    write_criterion_trajectories: bool = False,
    max_criteria_per_trial: int = 0,
    disable_criterion_early_stop: bool = False,
    force_rerun: bool = False,
    output_dir: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    aggregation_strategy: str = "llm_direct_trial_score",
    planner_enabled: bool = True,
    guard_rules_enabled: bool = True,
):
    _configure_runtime_env(
        matching_backend=matching_backend,
        criterion_path_samples=criterion_path_samples,
        criterion_enable_retry=criterion_enable_retry,
        write_criterion_trajectories=write_criterion_trajectories,
        max_criteria_per_trial=max_criteria_per_trial,
        disable_criterion_early_stop=disable_criterion_early_stop,
        aggregation_strategy=aggregation_strategy,
    )

    # Validate the configured external/local LLM endpoint before doing anything expensive.
    _prewarm_llm(matching_model)

    config_tag = (
        f"topn{top_n}_eval{retrieval_eval_top_n}_"
        f"rk{retrieval_k}_bm25{bm25_wt}_medcpt{medcpt_wt}_"
        f"mb{matching_backend}"
    )

    mode_dir = output_dir or ("results/criterion_mode" if matching_backend == "criterion" else "results/trial_mode")
    os.makedirs(mode_dir, exist_ok=True)

    # Automatically set matching results save path to a single JSONL file per dataset
    matching_save_path = os.path.join(mode_dir, f"matching_results_{corpus}.jsonl")
    
    # Modular save paths for individual evaluation
    modular_paths = {
        "keyword": os.path.join(mode_dir, f"keyword_results_{corpus}.jsonl"),
        "retrieval": os.path.join(mode_dir, f"retrieval_results_{corpus}.jsonl"),
        "matching": matching_save_path,
        "aggregation": os.path.join(mode_dir, f"aggregation_results_{corpus}.jsonl"),
        "ranking": os.path.join(mode_dir, f"ranking_results_{corpus}.jsonl"),
    }

    if force_rerun:
        for p in modular_paths.values():
            if os.path.exists(p):
                os.remove(p)
                print(f"[run_dataset] removed existing modular result: {p}", flush=True)

    os.environ["MATCHING_RESULTS_SAVE_PATH"] = matching_save_path
    print(f"[run_dataset] matching details will be appended to: {matching_save_path}", flush=True)

    result_path = (
        f"{mode_dir}/patient_level_workflow_full_{mode}_{planner_policy}_{corpus}_"
        f"{config_tag}_"
        f"{keyword_model.replace(':', '_')}_"
        f"{matching_model.replace(':', '_')}_"
        f"{aggregation_model.replace(':', '_')}.json"
    )

    failed_path = (
        f"{mode_dir}/patient_level_workflow_failed_{mode}_{planner_policy}_{corpus}_"
        f"{config_tag}_"
        f"{keyword_model.replace(':', '_')}_"
        f"{matching_model.replace(':', '_')}_"
        f"{aggregation_model.replace(':', '_')}.json"
    )

    if os.path.exists(result_path) and not force_rerun:
        with open(result_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"[run_dataset] loaded existing results: {len(results)} patients", flush=True)
    else:
        results = {}

    if os.path.exists(failed_path) and not force_rerun:
        with open(failed_path, "r", encoding="utf-8") as f:
            failed_patients = json.load(f)
        print(f"[run_dataset] loaded existing failed records: {len(failed_patients)} patients", flush=True)
    else:
        failed_patients = {}

    metrics_path = _metrics_path_from_result_path(result_path)

    print(f"[run_dataset] mode={mode}", flush=True)
    print(f"[run_dataset] matching_backend={matching_backend}", flush=True)
    print(f"[run_dataset] top_n={top_n}", flush=True)
    print(f"[run_dataset] retrieval_eval_top_n={retrieval_eval_top_n}", flush=True)
    print(f"[run_dataset] retrieval_k={retrieval_k}", flush=True)
    print(f"[run_dataset] compact_output={compact_output}", flush=True)
    print(f"[run_dataset] force_rerun={force_rerun}", flush=True)

    if matching_backend == "criterion":
        print(f"[run_dataset] criterion_path_samples={criterion_path_samples}", flush=True)
        print(f"[run_dataset] criterion_enable_retry={criterion_enable_retry}", flush=True)
        print(f"[run_dataset] write_criterion_trajectories={write_criterion_trajectories}", flush=True)
        print(f"[run_dataset] max_criteria_per_trial={max_criteria_per_trial}", flush=True)
        print(f"[run_dataset] early_stop_on_exclusion={not disable_criterion_early_stop}", flush=True)

    if mode == "planner":
        print(f"[run_dataset] planner_policy={planner_policy}", flush=True)
        if planner_policy in {"hybrid", "llm"}:
            print(f"[run_dataset] planner_model={planner_model}", flush=True)

    print("[run_dataset] initializing RetrievalService...", flush=True)
    retrieval_service = RetrievalService(corpus=corpus, verbose=True)
    print("[run_dataset] RetrievalService ready.", flush=True)

    print("[run_dataset] building graph...", flush=True)
    trajectory_logger = TrajectoryLogger(trajectory_log_path) if trajectory_log_path else None
    router = _build_router(
        mode,
        planner_policy,
        planner_model,
        planner_timeout,
        planner_enabled=planner_enabled,
        guard_rules_enabled=guard_rules_enabled,
    )
    app = build_graph(retrieval_service, mode=mode, router=router, trajectory_logger=trajectory_logger)
    print("[run_dataset] graph ready.", flush=True)

    with open(f"dataset/{corpus}/queries.jsonl", "r", encoding="utf-8") as f:
        lines = f.readlines()
    if limit is not None:
        lines = lines[:max(0, int(limit))]

    total = len(lines)
    skipped = 0
    succeeded = 0
    failed = 0

    for idx, line in enumerate(lines, start=1):
        entry = json.loads(line)
        patient_id = entry["_id"]
        patient_text = entry["text"]

        print(f"\n[run_dataset] processing patient {idx}/{total}: {patient_id}", flush=True)

        if patient_id in results and is_patient_completed(results[patient_id]):
            print(f"[run_dataset] skip completed patient: {patient_id}", flush=True)
            skipped += 1
            continue

        init_state = _build_init_state(
            patient_id=patient_id,
            patient_text=patient_text,
            corpus=corpus,
            keyword_model=keyword_model,
            matching_model=matching_model,
            aggregation_model=aggregation_model,
            planner_policy=planner_policy,
            planner_model=planner_model,
            mode=mode,
            retrieval_k=retrieval_k,
            bm25_wt=bm25_wt,
            medcpt_wt=medcpt_wt,
            top_n=top_n,
            retrieval_eval_top_n=retrieval_eval_top_n,
        )

        try:
            final_state = app.invoke(init_state)
            patient_output = final_state["final_output"]
            if compact_output:
                patient_output = _compact_patient_output(patient_output)

            results[patient_id] = patient_output

            # Append modular results for individual evaluation
            _append_modular_results(patient_id, patient_output, modular_paths)

            if patient_id in failed_patients:
                del failed_patients[patient_id]

            succeeded += 1
            print(f"[run_dataset] patient done: {patient_id}", flush=True)

            if save_every > 0 and (succeeded % save_every == 0):
                save_json(results, result_path)
                save_json(failed_patients, failed_path)
                print(f"[run_dataset] checkpoint saved after {succeeded} successes.", flush=True)

            if eval_every > 0 and (succeeded % eval_every == 0):
                try:
                    module_eval_report = evaluate_and_save_workflow_results(
                        results=results,
                        corpus=corpus,
                        output_path=metrics_path,
                    )
                    _print_module_metric_snapshot(module_eval_report)
                except Exception as eval_exc:
                    print(f"[run_dataset] periodic module evaluation failed: {eval_exc}", flush=True)

        except Exception as e:
            failed += 1
            failed_patients[patient_id] = {
                "patient_id": patient_id,
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            save_json(failed_patients, failed_path)
            print(f"[run_dataset] patient failed: {patient_id}", flush=True)
            print(f"[run_dataset] error: {e}", flush=True)

    save_json(results, result_path)
    save_json(failed_patients, failed_path)

    print("\n[run_dataset] finished.", flush=True)
    print(f"[run_dataset] total={total}", flush=True)
    print(f"[run_dataset] skipped={skipped}", flush=True)
    print(f"[run_dataset] succeeded_this_run={succeeded}", flush=True)
    print(f"[run_dataset] failed_this_run={failed}", flush=True)
    print(f"[run_dataset] results saved to: {result_path}", flush=True)
    print(f"[run_dataset] failed records saved to: {failed_path}", flush=True)

    try:
        final_module_eval_report = evaluate_and_save_workflow_results(
            results=results,
            corpus=corpus,
            output_path=metrics_path,
        )
        print(f"[run_dataset] module metrics saved to: {metrics_path}", flush=True)
        _print_module_metric_snapshot(final_module_eval_report)
    except Exception as eval_exc:
        print(f"[run_dataset] failed to refresh module metrics: {eval_exc}", flush=True)

    if trajectory_log_path and os.path.exists(trajectory_log_path):
        try:
            report = OfflineEvaluator().evaluate_trajectory_file(trajectory_log_path)
            trajectory_metrics_path = (
                trajectory_log_path.replace(".jsonl", "_metrics.json")
                if trajectory_log_path.endswith(".jsonl")
                else trajectory_log_path + "_metrics.json"
            )
            save_json(report, trajectory_metrics_path)
            print(f"[run_dataset] trajectory metrics saved to: {trajectory_metrics_path}", flush=True)
        except Exception as metric_exc:
            print(f"[run_dataset] failed to evaluate trajectories: {metric_exc}", flush=True)

    return {
        "result_path": result_path,
        "failed_path": failed_path,
        "total": total,
        "skipped": skipped,
        "succeeded": succeeded,
        "failed": failed,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the unified patient-level Trial CoRe workflow over a dataset. "
            "Supports fixed baseline mode and decision-layer planner mode."
        )
    )
    parser.add_argument("corpus")
    parser.add_argument("keyword_model")
    parser.add_argument("matching_model")
    parser.add_argument("aggregation_model")

    parser.add_argument("--mode", default="baseline", choices=VALID_MODES)
    parser.add_argument("--planner-policy", default="rule", choices=VALID_PLANNER_POLICIES_LIST)
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--planner-timeout", default=10.0, type=float)
    parser.add_argument("--trajectory-log", default=None)

    parser.add_argument("--top-n", default=10, type=int)
    parser.add_argument("--retrieval-eval-top-n", default=500, type=int)
    parser.add_argument("--retrieval-k", default=20, type=int)
    parser.add_argument("--bm25-wt", default=1, type=int)
    parser.add_argument("--medcpt-wt", default=1, type=int)

    parser.add_argument("--save-every", default=1, type=int)
    parser.add_argument("--eval-every", default=0, type=int)

    parser.add_argument("--compact-output", action="store_true")
    parser.add_argument("--no-compact-output", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")

    parser.add_argument("--matching-backend", choices=["trial", "criterion"], default="trial")
    parser.add_argument("--criterion-path-samples", default=1, type=int)
    parser.add_argument("--criterion-enable-retry", dest="criterion_enable_retry", action="store_true")
    parser.add_argument("--criterion-disable-retry", dest="criterion_enable_retry", action="store_false")
    parser.add_argument("--write-criterion-trajectories", action="store_true")
    parser.add_argument("--max-criteria-per-trial", default=0, type=int)
    parser.add_argument("--disable-criterion-early-stop", action="store_true")
    parser.add_argument("--output-dir", default=None, help="Directory to save results.")

    parser.set_defaults(criterion_enable_retry=True)
    args = parser.parse_args()

    planner_model = args.planner_model or args.keyword_model
    compact_output = True
    if args.no_compact_output:
        compact_output = False
    elif args.compact_output:
        compact_output = True

    run_dataset(
        corpus=args.corpus,
        keyword_model=args.keyword_model,
        matching_model=args.matching_model,
        aggregation_model=args.aggregation_model,
        mode=args.mode,
        planner_policy=args.planner_policy,
        planner_model=planner_model,
        planner_timeout=args.planner_timeout,
        trajectory_log_path=args.trajectory_log,
        top_n=args.top_n,
        retrieval_eval_top_n=args.retrieval_eval_top_n,
        retrieval_k=args.retrieval_k,
        bm25_wt=args.bm25_wt,
        medcpt_wt=args.medcpt_wt,
        save_every=args.save_every,
        eval_every=args.eval_every,
        compact_output=compact_output,
        matching_backend=args.matching_backend,
        criterion_path_samples=args.criterion_path_samples,
        criterion_enable_retry=args.criterion_enable_retry,
        write_criterion_trajectories=args.write_criterion_trajectories,
        max_criteria_per_trial=args.max_criteria_per_trial,
        disable_criterion_early_stop=args.disable_criterion_early_stop,
        force_rerun=args.force_rerun,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
