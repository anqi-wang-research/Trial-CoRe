import math

from trialcore.services.aggregation_service import (
    _parse_json_object,
    _validate_aggregation_result,
)
from trialcore.services.ranking_service import (
    RANKING_SCORE_VERSION,
    get_agg_score,
    rank_trials_for_patient,
)


def test_fenced_json_is_parsed_without_character_stripping():
    parsed = _parse_json_object(
        '```json\n{"relevance_score_R": 80, "eligibility_score_E": 40}\n```'
    )
    assert parsed["relevance_score_R"] == 80
    assert parsed["eligibility_score_E"] == 40


def test_aggregation_schema_enforces_score_constraints():
    valid = _validate_aggregation_result(
        {
            "relevance_score_R": 80,
            "eligibility_score_E": -20,
            "relevance_explanation": "relevant",
            "eligibility_explanation": "some uncertainty",
        }
    )
    assert valid["_meta"]["schema_valid"] is True

    try:
        _validate_aggregation_result(
            {"relevance_score_R": 40, "eligibility_score_E": 60}
        )
    except ValueError as exc:
        assert "-R <= E <= R" in str(exc)
    else:
        raise AssertionError("invalid E outside [-R, R] must be rejected")


def test_eligibility_adjusted_aggregation_score_is_bounded():
    assert get_agg_score({"relevance_score_R": 100, "eligibility_score_E": 100}) == 1.0
    assert get_agg_score({"relevance_score_R": 100, "eligibility_score_E": 0}) == 0.5
    assert get_agg_score({"relevance_score_R": 100, "eligibility_score_E": -100}) == 0.0
    assert get_agg_score({"relevance_score_R": 20, "eligibility_score_E": 30}) == 0.0


def test_available_components_keep_fixed_weights_and_are_versioned():
    ranked = rank_trials_for_patient(
        matching_results={},
        aggregation_results={
            "A": {"relevance_score_R": 100, "eligibility_score_E": 100},
        },
        retrieval_scores={"A": 0.5, "B": 1.0},
        candidate_trial_ids=["A", "B"],
    )
    by_id = {row["trial_id"]: row for row in ranked}

    # Fixed global weights preserve comparability across candidates with
    # different component coverage.
    assert math.isclose(by_id["A"]["final_score"], 0.675)
    assert math.isclose(by_id["A"]["component_weights"]["aggregation"], 0.60)
    assert math.isclose(by_id["A"]["component_weights"]["retrieval"], 0.15)
    assert by_id["A"]["match_label"] == "aggregation_only"
    # A retrieval-only candidate cannot be boosted to the full [0, 1] range.
    assert by_id["B"]["final_score"] == 0.15
    assert by_id["B"]["score_version"] == RANKING_SCORE_VERSION
    assert "legacy_final_score" in by_id["A"]


def test_failed_aggregation_is_not_treated_as_a_valid_component():
    ranked = rank_trials_for_patient(
        matching_results={},
        aggregation_results={"A": {"aggregation_error": True, "message": "bad json"}},
        retrieval_scores={"A": 2.0},
        candidate_trial_ids=["A"],
    )
    assert ranked[0]["final_score"] == 0.15
    assert ranked[0]["ranking_source"] == "retrieval"
