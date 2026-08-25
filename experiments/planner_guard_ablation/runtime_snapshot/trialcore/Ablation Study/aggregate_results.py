import os
import json
import glob
import pandas as pd
import argparse

def collect_metrics(results_dir="results/trial_mode"):
    metric_files = glob.glob(os.path.join(results_dir, "*_module_metrics.json"))
    all_metrics = []

    for file in metric_files:
        with open(file, 'r') as f:
            data = json.load(f)
            
            # Extract key metrics.
            entry = {
                "filename": os.path.basename(file),
                "retrieval_r500": data.get("retrieval_evaluation", {}).get("metrics@500", {}).get("Recall@500"),
                "matching_f1": data.get("matching_evaluation", {}).get("binary_metrics_micro", {}).get("f1"),
                "matching_ndcg10": data.get("matching_evaluation", {}).get("confidence_ranking_diagnostics", {}).get("NDCG@10"),
                "ranking_ndcg10": data.get("ranking_evaluation", {}).get("metrics@10", {}).get("NDCG@10"),
            }
            all_metrics.append(entry)
    
    return pd.DataFrame(all_metrics)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="results/trial_mode", help="Directory containing metric files")
    parser.add_argument("--output", default="experiment_summary.csv", help="Output CSV file")
    args = parser.parse_args()

    df = collect_metrics(args.dir)
    df.to_csv(args.output, index=False)
    print(f"Summary saved to {args.output}")
    print(df.to_string())

if __name__ == "__main__":
    main()
