from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy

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


def _prewarm_llm(model_name: str) -> None:
    base_url, _ = require_openai_compatible_config()
    label = provider_label()
    print(f"[run_case] checking LLM endpoint provider={label} base_url={base_url}...", flush=True)
    try:
        model_names = list_models_best_effort()
        if model_names:
            if model_name not in model_names and (model_name + ":latest") not in model_names:
                print(f"WARNING: Model '{model_name}' not found in remote model list. Available: {model_names}", flush=True)
            else:
                print(f"[run_case] target model '{model_name}' found in model list.", flush=True)
        else:
            print("[run_case] model list unavailable; skipping model existence preflight.", flush=True)
        print("[run_case] LLM endpoint configuration verified.", flush=True)
    except Exception as e:
        print(f"CRITICAL: Failed to verify LLM endpoint at {base_url}. Error: {e}", flush=True)
        raise ConnectionError(f"LLM endpoint verification failed: {e}")


def _configure_runtime_env(
    matching_backend: str,
    criterion_path_samples: int,
    criterion_enable_retry: bool,
    write_criterion_trajectories: bool,
    max_criteria_per_trial: int,
    disable_criterion_early_stop: bool,
) -> None:
    os.environ["TRIALCORE_PLANNER_MATCHING_BACKEND"] = matching_backend
    os.environ["TRIALCORE_PLANNER_CRITERION_PATH_SAMPLES"] = str(max(1, int(criterion_path_samples)))
    os.environ["TRIALCORE_PLANNER_CRITERION_ENABLE_RETRY"] = "1" if criterion_enable_retry else "0"
    os.environ["TRIALCORE_PLANNER_WRITE_CRITERION_TRAJECTORIES"] = "1" if write_criterion_trajectories else "0"
    os.environ["TRIALCORE_PLANNER_MAX_CRITERIA_PER_TRIAL"] = str(max(0, int(max_criteria_per_trial)))
    os.environ["TRIALCORE_PLANNER_EARLY_STOP_ON_EXCLUSION"] = "0" if disable_criterion_early_stop else "1"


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
        "top_n": top_n,
        "mode": mode,
        "current_step": "init",
        "current_action": "keyword",
        "retry_count": 0,
        "action_path": [],
        "service_results": {},
        "logs": [],
        "warnings": [],
        "errors": [],
    }


def _build_router(mode: str, planner_policy: str, planner_model: str | None, planner_timeout: float) -> PlannerRouter | None:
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
    )


def run_single_case(
    corpus: str,
    keyword_model: str,
    matching_model: str,
    aggregation_model: str,
    patient_id: str = "demo-patient",
    patient_text: str = "Patient is a 45-year-old man with a history of anaplastic astrocytoma of the spine.",
    mode: str = "baseline",
    planner_policy: str = "rule",
    planner_model: str | None = None,
    planner_timeout: float = 10.0,
    trajectory_log_path: str | None = None,
    top_n: int = 10,
    retrieval_k: int = 20,
    bm25_wt: int = 1,
    medcpt_wt: int = 1,
    compact_output: bool = True,
    matching_backend: str = "trial",
    criterion_path_samples: int = 1,
    criterion_enable_retry: bool = True,
    write_criterion_trajectories: bool = False,
    max_criteria_per_trial: int = 0,
    disable_criterion_early_stop: bool = False,
):
    _configure_runtime_env(
        matching_backend=matching_backend,
        criterion_path_samples=criterion_path_samples,
        criterion_enable_retry=criterion_enable_retry,
        write_criterion_trajectories=write_criterion_trajectories,
        max_criteria_per_trial=max_criteria_per_trial,
        disable_criterion_early_stop=disable_criterion_early_stop,
    )

    # Validate the configured external/local LLM endpoint before running the case.
    _prewarm_llm(matching_model)

    print(f"[run_case] mode={mode}", flush=True)
    print(f"[run_case] matching_backend={matching_backend}", flush=True)
    print(f"[run_case] top_n={top_n}", flush=True)

    if matching_backend == "criterion":
        print(f"[run_case] criterion_path_samples={criterion_path_samples}", flush=True)
        print(f"[run_case] criterion_enable_retry={criterion_enable_retry}", flush=True)
        print(f"[run_case] write_criterion_trajectories={write_criterion_trajectories}", flush=True)
        print(f"[run_case] max_criteria_per_trial={max_criteria_per_trial}", flush=True)
        print(f"[run_case] early_stop_on_exclusion={not disable_criterion_early_stop}", flush=True)

    if mode == "planner":
        print(f"[run_case] planner_policy={planner_policy}", flush=True)
        if planner_policy in {"hybrid", "llm"}:
            print(f"[run_case] planner_model={planner_model}", flush=True)

    print("[run_case] initializing RetrievalService...", flush=True)
    retrieval_service = RetrievalService(corpus=corpus, verbose=True)
    print("[run_case] RetrievalService ready.", flush=True)

    print("[run_case] building graph...", flush=True)
    trajectory_logger = TrajectoryLogger(trajectory_log_path) if trajectory_log_path else None
    router = _build_router(mode, planner_policy, planner_model, planner_timeout)
    app = build_graph(retrieval_service, mode=mode, router=router, trajectory_logger=trajectory_logger)
    print("[run_case] graph ready.", flush=True)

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
    )

    print("[run_case] invoking workflow...", flush=True)
    final_state = app.invoke(init_state)
    print("[run_case] workflow finished.", flush=True)

    if compact_output and isinstance(final_state, dict) and "final_output" in final_state:
        final_state["final_output"] = _compact_patient_output(final_state["final_output"])

    return final_state


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run one patient case through the unified Trial CoRe workflow. "
            "Supports fixed baseline mode and decision-layer planner mode."
        )
    )
    parser.add_argument("corpus")
    parser.add_argument("keyword_model")
    parser.add_argument("matching_model")
    parser.add_argument("aggregation_model")
    parser.add_argument("--patient-id", default="demo-patient")
    parser.add_argument(
        "--patient-text",
        default="Patient is a 45-year-old man with a history of anaplastic astrocytoma of the spine.",
    )
    parser.add_argument("--mode", default="baseline", choices=VALID_MODES)
    parser.add_argument("--planner-policy", default="rule", choices=VALID_PLANNER_POLICIES_LIST)
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--planner-timeout", default=10.0, type=float)
    parser.add_argument("--trajectory-log", default=None)
    parser.add_argument("--output", default=None)

    parser.add_argument("--top-n", default=10, type=int)
    parser.add_argument("--retrieval-k", default=20, type=int)
    parser.add_argument("--bm25-wt", default=1, type=int)
    parser.add_argument("--medcpt-wt", default=1, type=int)

    parser.add_argument("--compact-output", action="store_true")
    parser.add_argument("--no-compact-output", action="store_true")

    parser.add_argument("--matching-backend", choices=["trial", "criterion"], default="trial")
    parser.add_argument("--criterion-path-samples", default=1, type=int)
    parser.add_argument("--criterion-enable-retry", dest="criterion_enable_retry", action="store_true")
    parser.add_argument("--criterion-disable-retry", dest="criterion_enable_retry", action="store_false")
    parser.add_argument("--write-criterion-trajectories", action="store_true")
    parser.add_argument("--max-criteria-per-trial", default=0, type=int)
    parser.add_argument("--disable-criterion-early-stop", action="store_true")

    parser.set_defaults(criterion_enable_retry=True)
    args = parser.parse_args()

    planner_model = args.planner_model or args.keyword_model
    compact_output = True
    if args.no_compact_output:
        compact_output = False
    elif args.compact_output:
        compact_output = True

    final_state = run_single_case(
        corpus=args.corpus,
        keyword_model=args.keyword_model,
        matching_model=args.matching_model,
        aggregation_model=args.aggregation_model,
        patient_id=args.patient_id,
        patient_text=args.patient_text,
        mode=args.mode,
        planner_policy=args.planner_policy,
        planner_model=planner_model,
        planner_timeout=args.planner_timeout,
        trajectory_log_path=args.trajectory_log,
        top_n=args.top_n,
        retrieval_k=args.retrieval_k,
        bm25_wt=args.bm25_wt,
        medcpt_wt=args.medcpt_wt,
        compact_output=compact_output,
        matching_backend=args.matching_backend,
        criterion_path_samples=args.criterion_path_samples,
        criterion_enable_retry=args.criterion_enable_retry,
        write_criterion_trajectories=args.write_criterion_trajectories,
        max_criteria_per_trial=args.max_criteria_per_trial,
        disable_criterion_early_stop=args.disable_criterion_early_stop,
    )

    output = final_state["final_output"]
    save_path = args.output or (
        f"results/run_case_{args.mode}_{args.planner_policy}_{args.corpus}_"
        f"{args.keyword_model.replace(':', '_')}_"
        f"{args.matching_model.replace(':', '_')}_"
        f"{args.aggregation_model.replace(':', '_')}.json"
    )
    save_json(output, save_path)

    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)
    print(f"[run_case] saved to: {save_path}", flush=True)


if __name__ == "__main__":
    main()
