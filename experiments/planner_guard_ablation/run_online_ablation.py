from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from evaluation_v2.workflow_metrics import evaluate_rows
from trialcore.utils.io_utils import read_jsonl
from trialcore.run_dataset import run_dataset

from .retrieval_faults import install_retrieval_fault


VARIANTS = {
    "full": (True, True),
    "wo_planner": (False, True),
    "wo_guard": (True, False),
    "wo_planner_guard": (False, False),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a fair planner/guard factorial ablation."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-id", default="llama8b")
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--retrieval-profile",
        choices=["clean", "empty", "truncate_50", "replace_10", "replace_20", "distractor_20"],
        default="clean",
    )
    parser.add_argument("--fault-seed", type=int, default=1234)
    parser.add_argument(
        "--result-root",
        default="results_v2/E3_planner_guard_fair",
        type=Path,
    )
    args = parser.parse_args()

    planner_enabled, guard_enabled = VARIANTS[args.variant]
    limit_tag = f"limit{args.limit}" if args.limit is not None else "full"
    output_dir = (
        args.result_root
        / args.dataset
        / args.model_id
        / "criterion"
        / args.variant
        / args.retrieval_profile
        / limit_tag
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory = output_dir / "trajectory.jsonl"
    protocol = {
        "dataset": args.dataset,
        "model_id": args.model_id,
        "served_model_name": args.served_model_name,
        "variant": args.variant,
        "planner_enabled": planner_enabled,
        "guard_rules_enabled": guard_enabled,
        "planner_policy": "rule",
        "matching_backend": "criterion",
        "aggregation_strategy": "full_weighted",
        "top_n": 25,
        "retrieval_eval_top_n": 500,
        "retrieval_k": 20,
        "bm25_wt": 1,
        "medcpt_wt": 1,
        "seed": 1234,
        "temperature": 0.0,
        "limit": args.limit,
        "dry_run": args.dry_run,
        "retrieval_profile": args.retrieval_profile,
        "fault_seed": args.fault_seed,
        "llm_fault_profile": os.getenv("TRIALCORE_FAULT_PROFILE", "clean"),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.retrieval_profile != "clean":
        install_retrieval_fault(args.retrieval_profile, args.fault_seed)

    outcome = run_dataset(
        corpus=args.dataset,
        keyword_model=args.served_model_name,
        matching_model=args.served_model_name,
        aggregation_model=args.served_model_name,
        planner_model=args.served_model_name,
        mode="planner",
        planner_policy="rule",
        trajectory_log_path=str(trajectory),
        top_n=25,
        retrieval_eval_top_n=500,
        retrieval_k=20,
        bm25_wt=1,
        medcpt_wt=1,
        save_every=1,
        eval_every=0,
        compact_output=False,
        matching_backend="criterion",
        criterion_path_samples=1,
        criterion_enable_retry=True,
        write_criterion_trajectories=True,
        max_criteria_per_trial=0,
        disable_criterion_early_stop=False,
        force_rerun=args.force,
        output_dir=str(output_dir),
        limit=args.limit,
        dry_run=args.dry_run,
        aggregation_strategy="full_weighted",
        planner_enabled=planner_enabled,
        guard_rules_enabled=guard_enabled,
    )

    workflow_metrics = (
        evaluate_rows(read_jsonl(trajectory)) if trajectory.is_file() else {}
    )
    protocol["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary = {
        "protocol": protocol,
        "outcome": outcome,
        "workflow_metrics": workflow_metrics,
    }
    (output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
