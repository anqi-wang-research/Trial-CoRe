from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


KNOWN_STRATEGIES = {
    "full_weighted",
    "simple_mean",
    "hard_rule",
    "no_uncertainty_penalty",
    "no_criterion_weight",
    "retrieval_only",
}

UNKNOWN_LABELS = {"unknown", "not enough information", "insufficient evidence", ""}


@dataclass(frozen=True)
class CriterionDecision:
    criterion_id: str
    criterion_type: str
    label: str
    confidence: float | None = None
    evidence_present: bool = False
    is_key_criterion: bool = False
    weight: float = 1.0


@dataclass
class AggregationResult:
    trial_id: str
    final_score: float
    eligibility_label: str
    included_count: int
    excluded_count: int
    unknown_count: int
    conflict_count: int
    strategy: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Preserve the legacy ranking contract while exposing a normalized score.
        payload["relevance_score_R"] = 100.0
        payload["eligibility_score_E"] = 100.0 * self.final_score
        return payload


def _finite_clamped(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return low
    if not math.isfinite(number):
        return low
    return min(high, max(low, number))


def _canonical_label(criterion_type: str, label: str) -> str:
    value = str(label or "").strip().lower()
    if value in UNKNOWN_LABELS:
        return "unknown"
    if criterion_type == "inclusion":
        if value in {"included", "eligible", "yes", "met", "satisfied"}:
            return "pass"
        if value in {"not included", "ineligible", "no", "not met", "unsatisfied"}:
            return "fail"
    elif criterion_type == "exclusion":
        if value in {"not excluded", "eligible", "no", "not met", "absent"}:
            return "pass"
        if value in {"excluded", "ineligible", "yes", "met", "present"}:
            return "fail"
    return "unknown"


def _deduplicate(decisions: Iterable[CriterionDecision]) -> tuple[list[CriterionDecision], int]:
    unique: dict[tuple[str, str], CriterionDecision] = {}
    duplicate_count = 0
    for decision in decisions:
        criterion_type = decision.criterion_type.strip().lower()
        if criterion_type not in {"inclusion", "exclusion"}:
            continue
        key = (criterion_type, str(decision.criterion_id))
        if key in unique:
            duplicate_count += 1
            old = unique[key]
            old_conf = _finite_clamped(old.confidence, 0.0, 1.0)
            new_conf = _finite_clamped(decision.confidence, 0.0, 1.0)
            if new_conf > old_conf or (decision.evidence_present and not old.evidence_present):
                unique[key] = decision
        else:
            unique[key] = decision
    return list(unique.values()), duplicate_count


def aggregate_trial(
    trial_id: str,
    decisions: Iterable[CriterionDecision],
    strategy: str = "full_weighted",
    config: dict[str, Any] | None = None,
) -> AggregationResult:
    if strategy not in KNOWN_STRATEGIES:
        raise ValueError(f"Unknown aggregation strategy: {strategy}")
    config = config or {}
    rows, duplicate_count = _deduplicate(decisions)
    if strategy == "retrieval_only":
        return AggregationResult(
            trial_id=trial_id,
            final_score=0.0,
            eligibility_label="retrieval_only",
            included_count=0,
            excluded_count=0,
            unknown_count=0,
            conflict_count=0,
            strategy=strategy,
            details={"status": "retrieval_only", "duplicate_count": duplicate_count},
        )
    if not rows:
        return AggregationResult(
            trial_id=trial_id,
            final_score=0.0,
            eligibility_label="insufficient_evidence",
            included_count=0,
            excluded_count=0,
            unknown_count=0,
            conflict_count=0,
            strategy=strategy,
            details={"status": "empty_criteria", "duplicate_count": duplicate_count},
        )

    unknown_penalty = _finite_clamped(config.get("unknown_penalty", 0.25), 0.0, 1.0)
    key_weight = max(1.0, _finite_clamped(config.get("key_criterion_weight", 2.0), 1.0, 10.0))
    hard_exclusion = False
    included_count = excluded_count = unknown_count = 0
    weighted_sum = weight_sum = 0.0
    simple_values: list[float] = []
    components = []

    for row in rows:
        canonical = _canonical_label(row.criterion_type, row.label)
        if canonical == "pass":
            value = 1.0
            included_count += 1
        elif canonical == "fail":
            value = -1.0
            excluded_count += 1
            if row.criterion_type == "exclusion" and row.is_key_criterion:
                hard_exclusion = True
        else:
            value = 0.0
            unknown_count += 1

        confidence = _finite_clamped(row.confidence if row.confidence is not None else (0.7 if row.evidence_present else 0.4))
        weight = max(0.0, _finite_clamped(row.weight, 0.0, 10.0))
        if strategy == "no_criterion_weight":
            weight = 1.0
        elif row.is_key_criterion:
            weight *= key_weight
        contribution = value * confidence
        simple_values.append(value)
        weighted_sum += contribution * weight
        weight_sum += weight
        components.append(
            {
                "criterion_id": row.criterion_id,
                "criterion_type": row.criterion_type,
                "canonical_label": canonical,
                "confidence": confidence,
                "weight": weight,
                "contribution": contribution * weight,
            }
        )

    if strategy == "simple_mean":
        score = sum(simple_values) / len(simple_values)
    else:
        score = weighted_sum / weight_sum if weight_sum > 0 else 0.0

    if strategy == "hard_rule" and hard_exclusion:
        score = -1.0
    elif strategy != "no_uncertainty_penalty":
        score -= unknown_penalty * unknown_count / len(rows)

    score = min(1.0, max(-1.0, score))
    if score >= 0.25:
        label = "eligible"
    elif score <= -0.25:
        label = "ineligible"
    else:
        label = "unknown"
    return AggregationResult(
        trial_id=trial_id,
        final_score=score,
        eligibility_label=label,
        included_count=included_count,
        excluded_count=excluded_count,
        unknown_count=unknown_count,
        conflict_count=0,
        strategy=strategy,
        details={
            "status": "ok",
            "hard_exclusion": hard_exclusion,
            "duplicate_count": duplicate_count,
            "criterion_count": len(rows),
            "components": components,
        },
    )


def decisions_from_matching(matching: dict[str, Any]) -> list[CriterionDecision]:
    decisions: list[CriterionDecision] = []
    for criterion_type in ("inclusion", "exclusion"):
        values = matching.get(criterion_type, {}) if isinstance(matching, dict) else {}
        if not isinstance(values, dict):
            continue
        for criterion_id, triplet in values.items():
            if not isinstance(triplet, (list, tuple)) or len(triplet) < 3:
                continue
            evidence = triplet[1] if isinstance(triplet[1], list) else []
            decisions.append(
                CriterionDecision(
                    criterion_id=str(criterion_id),
                    criterion_type=criterion_type,
                    label=str(triplet[2]),
                    evidence_present=bool(evidence),
                )
            )
    if not decisions and isinstance(matching, dict) and "match" in matching:
        decisions.append(
            CriterionDecision(
                criterion_id="trial_level",
                criterion_type="inclusion",
                label=str(matching.get("match", "unknown")),
                confidence=_finite_clamped(matching.get("confidence", 0.0)),
                evidence_present=bool(matching.get("reason") or matching.get("evidence")),
                is_key_criterion=True,
            )
        )
    return decisions

