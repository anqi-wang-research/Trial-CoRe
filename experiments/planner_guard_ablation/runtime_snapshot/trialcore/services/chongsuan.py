from __future__ import annotations
import json
import statistics
from collections import defaultdict

RESULT_PATH = "results/your_patient_level_result.json"
QRELS_PATH = "dataset/sigir/qrels/test.tsv"
K = 500


def load_results(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_qrels(path: str) -> dict[str, dict[str, float]]:
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue

            # Support common formats:
            # qid \t docid \t rel
            # qid \t _ \t docid \t rel
            if len(parts) == 3:
                qid, docid, rel = parts
            else:
                qid, _, docid, rel = parts[:4]

            try:
                rel = float(rel)
            except Exception:
                continue

            qrels[qid][docid] = rel
    return qrels


def get_retrieved_ids(patient_blob: dict) -> list[str]:
    # Prefer results from the retrieval stage.
    ids = patient_blob.get("retrieved_trial_ids")
    if isinstance(ids, list):
        return [str(x) for x in ids]

    # Some versions may store retrieval output under another field.
    retrieval = patient_blob.get("retrieval_results", {})
    ids = retrieval.get("retrieved_trial_ids")
    if isinstance(ids, list):
        return [str(x) for x in ids]

    return []


def graded_recall_at_k(retrieved_ids: list[str], qrels_for_patient: dict[str, float], k: int) -> float | None:
    denom = sum(v for v in qrels_for_patient.values() if v > 0)
    if denom <= 0:
        return None

    seen = set()
    topk = []
    for docid in retrieved_ids:
        if docid in seen:
            continue
        seen.add(docid)
        topk.append(docid)
        if len(topk) >= k:
            break

    num = 0.0
    for docid in topk:
        if docid in qrels_for_patient:
            num += max(0.0, qrels_for_patient[docid])

    return num / denom


def main():
    results = load_results(RESULT_PATH)
    qrels = load_qrels(QRELS_PATH)

    recalls = []
    used = 0
    missing = 0

    for qid, qrels_for_patient in qrels.items():
        patient_blob = results.get(qid)
        if not isinstance(patient_blob, dict):
            missing += 1
            continue

        retrieved_ids = get_retrieved_ids(patient_blob)
        if not retrieved_ids:
            missing += 1
            continue

        r = graded_recall_at_k(retrieved_ids, qrels_for_patient, K)
        if r is None:
            continue
        recalls.append(r)
        used += 1

    if not recalls:
        print("No usable queries found.")
        return

    print(f"Recall@{K} = {sum(recalls) / len(recalls):.12f}")
    print(f"Recall@{K}_std = {statistics.pstdev(recalls):.12f}")
    print(f"num_queries_used = {used}")
    print(f"num_queries_missing = {missing}")


if __name__ == "__main__":
    main()
