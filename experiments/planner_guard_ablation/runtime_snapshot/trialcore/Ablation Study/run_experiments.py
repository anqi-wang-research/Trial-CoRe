import subprocess
import json
import os
import argparse
from datetime import datetime

# Experiment matrix.
EXPERIMENTS = {
    "ablation": [
        {
            "name": "baseline_trial",
            "params": {
                "mode": "baseline",
                "matching_backend": "trial"
            }
        },
        {
            "name": "baseline_criterion",
            "params": {
                "mode": "baseline",
                "matching_backend": "criterion"
            }
        },
        {
            "name": "planner_rule",
            "params": {
                "mode": "planner",
                "planner_policy": "rule"
            }
        },
        {
            "name": "no_keyword_ablation",
            "params": {
                "mode": "baseline",
                "keyword_model": "none"  # Handled as the keyword-stage ablation.
            }
        }
    ],
    "hyperparameter": [
        {
            "name": "top_n_tuning",
            "params": {
                "top_n": [5, 10, 20]
            }
        },
        {
            "name": "retrieval_weights",
            "params": {
                "bm25_wt": [1, 2, 3],
                "medcpt_wt": [1, 2, 3]
            }
        }
    ]
}

def run_cmd(cmd):
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error executing command: {result.stderr}")
    return result.stdout

def main():
    parser = argparse.ArgumentParser(description="Run Trial CoRe workflow experiments")
    parser.add_argument("--corpus", default="sigir", help="Dataset name")
    parser.add_argument("--keyword_model", default="gpt-4o-mini", help="Keyword model")
    parser.add_argument("--matching_model", default="gpt-4o-mini", help="Matching model")
    parser.add_argument("--aggregation_model", default="gpt-4o-mini", help="Aggregation model")
    args = parser.parse_args()

    results_summary = []

    # Run ablation experiments.
    print("=== Running Ablation Experiments ===")
    for exp in EXPERIMENTS["ablation"]:
        print(f"Running experiment: {exp['name']}")
        cmd = [
            "python", "run_dataset.py",
            args.corpus,
            exp["params"].get("keyword_model", args.keyword_model),
            args.matching_model,
            args.aggregation_model,
            "--mode", exp["params"].get("mode", "baseline"),
            "--matching-backend", exp["params"].get("matching_backend", "trial"),
        ]
        if "planner_policy" in exp["params"]:
            cmd.extend(["--planner-policy", exp["params"]["planner_policy"]])
        
        run_cmd(cmd)

    # Run the Top-N sensitivity experiment.
    print("=== Running Hyperparameter Tuning ===")
    for val in EXPERIMENTS["hyperparameter"][0]["params"]["top_n"]:
        print(f"Tuning top_n = {val}")
        cmd = [
            "python", "run_dataset.py",
            args.corpus,
            args.keyword_model,
            args.matching_model,
            args.aggregation_model,
            "--top-n", str(val)
        ]
        run_cmd(cmd)

if __name__ == "__main__":
    main()
