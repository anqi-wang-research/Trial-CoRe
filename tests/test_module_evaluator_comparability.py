from trialcore.evaluation.module_evaluator import (
    _evaluate_ranking,
    _evaluate_retrieval,
)


def test_missing_retrieval_patient_is_zero_in_macro_average():
    qrels = {
        "present": {"R1": 2.0},
        "missing": {"R2": 2.0},
    }
    results = {
        "present": {"retrieved_trial_ids": ["R1"]},
    }

    report = _evaluate_retrieval(results, qrels)

    assert report["metrics@10"]["Recall@10"] == 0.5
    assert report["metrics@10"]["num_queries_used"] == 2.0
    assert report["coverage"]["num_missing_queries"] == 1.0
    assert report["settings"]["missing_patient_policy"] == "zero"


def test_ranking_recall_uses_raw_top10_before_judgment_filtering():
    qrels = {
        "patient": {
            "R_AT_11": 2.0,
            "R_AT_12": 2.0,
        }
    }
    ranked = [{"trial_id": f"U{i}"} for i in range(1, 11)]
    ranked.extend(
        [
            {"trial_id": "R_AT_11"},
            {"trial_id": "R_AT_12"},
        ]
    )
    results = {"patient": {"ranked_results": ranked}}

    report = _evaluate_ranking(results, qrels)

    assert report["metrics@10"]["Recall@10"] == 0.0
    assert report["metrics@10"]["NDCG@10"] == 0.0
    assert report["metrics@10"]["MRR@10"] == 0.0
    assert report["settings"]["ignore_unjudged_ranked_trials"] is False
    assert report["settings"]["idcg_scope"] == "full_qrels"


def test_unjudged_trials_keep_their_original_rank_positions():
    qrels = {"patient": {"R": 2.0}}
    results = {
        "patient": {
            "ranked_results": [
                {"trial_id": "U1"},
                {"trial_id": "U2"},
                {"trial_id": "R"},
            ]
        }
    }

    report = _evaluate_ranking(results, qrels)

    assert report["metrics@10"]["MRR@10"] == 1.0 / 3.0
    assert report["metrics@10"]["Recall@10"] == 1.0
