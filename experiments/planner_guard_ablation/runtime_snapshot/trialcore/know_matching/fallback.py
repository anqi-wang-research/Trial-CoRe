from __future__ import annotations

from .action_kb import build_canonical_path
from .schema import FinalOutput


def fallback_path(required_actions: list[str], criterion_type: str) -> list[str]:
    return build_canonical_path(required_actions, criterion_type)


def fallback_output(criterion_type: str, reason: str = "") -> FinalOutput:
    del criterion_type
    explanation = "Not enough information to reach a reliable criterion-level decision."
    if reason:
        explanation = f"{explanation} Validation fallback: {reason}"
    return FinalOutput(
        explanation=explanation,
        evidence_sentence_ids=[],
        sufficiency="insufficient",
        label="not enough information",
        confidence=0.2,
    )
