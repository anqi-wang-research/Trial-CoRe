
import argparse
import json
import os
import random
import pandas as pd
from pathlib import Path

def sample_for_annotation(
    results_file: str,
    output_dir: str,
    sample_n: int = 30,
    random_seed: int = 42,
):
    """
    Reads matching results, samples patient-trial pairs, and extracts criterion-level
    judgments for human annotation.
    """
    results_path = Path(results_file)
    if not results_path.exists():
        print(f"Error: Results file not found at {results_file}")
        return

    # 1. Read all criterion results from the matching results file
    all_criteria = []
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                patient_id = data.get("patient_id")
                trial_id = data.get("trial_id")
                criterion_results = data.get("criterion_results", [])

                if not patient_id or not trial_id or not criterion_results:
                    continue

                for criterion in criterion_results:
                    # We only care about definitive judgments made by the model
                    if criterion.get("judgment") in ["Met", "Not Met"]:
                        all_criteria.append({
                            "patient_id": patient_id,
                            "trial_id": trial_id,
                            "criterion_text": criterion.get("criterion"),
                            "criterion_type": criterion.get("type"),
                            "model_judgment": criterion.get("judgment"),
                            "evidence_text": criterion.get("reason"), # Assuming 'reason' contains the evidence
                        })
            except json.JSONDecodeError:
                print(f"Warning: Skipping malformed line in {results_file}")
                continue
    
    if not all_criteria:
        print("Error: No valid criterion results found in the file.")
        return

    # 2. Create a unique list of patient-trial pairs
    patient_trial_pairs = sorted(list({(c["patient_id"], c["trial_id"]) for c in all_criteria}))
    
    if len(patient_trial_pairs) < sample_n:
        print(f"Warning: Requested sample size {sample_n} is larger than available pairs {len(patient_trial_pairs)}. Using all available pairs.")
        sample_n = len(patient_trial_pairs)

    # 3. Sample N pairs
    random.seed(random_seed)
    sampled_pairs = random.sample(patient_trial_pairs, sample_n)
    sampled_pairs_set = set(sampled_pairs)

    # 4. Filter the criteria to only include those from the sampled pairs
    sampled_criteria = [
        c for c in all_criteria 
        if (c["patient_id"], c["trial_id"]) in sampled_pairs_set
    ]

    # 5. Create a DataFrame and save to CSV
    df = pd.DataFrame(sampled_criteria)
    
    # Add an empty column for the human annotator
    df["human_label"] = ""
    
    output_filename = results_path.stem.replace("matching_results_", "")
    output_csv_path = Path(output_dir) / f"annotation_samples_{output_filename}.csv"
    
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")
    
    print(f"Successfully created annotation file with {len(df)} criteria from {sample_n} patient-trial pairs.")
    print(f"File saved to: {output_csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Sample criterion-level results for human annotation.")
    parser.add_argument(
        "results_file",
        help="Path to the matching_results_*.jsonl file."
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation/human_evaluation/annotation_data",
        help="Directory to save the output CSV file."
    )
    parser.add_argument(
        "--sample-n",
        type=int,
        default=30,
        help="Number of patient-trial pairs to sample."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling."
    )
    args = parser.parse_args()

    sample_for_annotation(
        results_file=args.results_file,
        output_dir=args.output_dir,
        sample_n=args.sample_n,
        random_seed=args.seed,
    )

if __name__ == "__main__":
    main()
