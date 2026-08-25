from trialcore.services.matching_service import (
    _classify_two_stage,
    _criterion_eligibility_features,
)
from trialcore.services.ranking_service import get_matching_score


def _result(items, **meta):
    return {
        "_meta": {
            "criterion_results": items,
            "path_legality_rate": 1.0,
            "weak_trajectory_ratio": 0.0,
            "unknown_criteria_count": 0,
            **meta,
        }
    }


def _criterion(kind, label, confidence=0.9, evidence=True, quality=1.0, fallback=False):
    return {
        "criterion_type": kind,
        "label": label,
        "confidence": confidence,
        "evidence_sentence_ids": [0] if evidence else [],
        "trajectory_quality_score": quality,
        "fallback_used": fallback,
    }


def test_unknown_is_neutral():
    features = _criterion_eligibility_features(
        _result([_criterion("inclusion", "not enough information")], unknown_criteria_count=1)
    )
    assert features["criterion_signed_score"] == 0.0
    assert features["criterion_utility"] == 0.5


def test_evidenced_high_confidence_exclusion_is_hard():
    features = _criterion_eligibility_features(
        _result([_criterion("exclusion", "excluded", confidence=0.9, evidence=True)])
    )
    assert features["hard_exclusion"] is True
    assert features["criterion_signed_score"] <= -0.85
    assert _classify_two_stage({"match": "yes"}, features) == "relevant-but-excluded"


def test_weak_unsupported_exclusion_is_not_hard_veto():
    features = _criterion_eligibility_features(
        _result([_criterion("exclusion", "excluded", confidence=0.5, evidence=False, quality=0.4)])
    )
    assert features["hard_exclusion"] is False


def test_two_stage_ranking_reads_verified_score_before_trial_label():
    matching = {
        "match": "yes",
        "confidence": 0.9,
        "_meta": {
            "two_stage": True,
            "stage": "criterion_verified",
            "criterion_signed_score": -0.6,
        },
    }
    assert get_matching_score(matching) == -0.6
