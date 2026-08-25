from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


VALID_ACTIONS = {
    "parse_criterion",
    "decompose_requirement",
    "resolve_boolean_logic",
    "locate_patient_evidence",
    "normalize_medical_terms",
    "check_temporal_constraint",
    "check_numeric_threshold",
    "check_treatment_history",
    "check_negation_scope",
    "assess_sufficiency",
    "infer_label",
    "finalize_output",
}

INCLUSION_LABELS = {"included", "not included", "not enough information", "not applicable"}
EXCLUSION_LABELS = {"excluded", "not excluded", "not enough information", "not applicable"}
STRONG_LABELS = {"included", "not included", "excluded", "not excluded"}


@dataclass
class Criterion:
    criterion_id: str
    criterion_type: str
    text: str


@dataclass
class ValidationReport:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryStep:
    action: str
    thought_summary: str
    observation: str
    evidence_sentence_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FinalOutput:
    explanation: str
    evidence_sentence_ids: list[int] = field(default_factory=list)
    sufficiency: str = "insufficient"
    label: str = "not enough information"
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriterionMatchResult:
    criterion_id: str
    criterion_type: str
    criterion_text: str
    required_actions: list[str]
    generated_paths: list[list[str]]
    selected_path: list[str]
    steps: list[TrajectoryStep]
    final_output: FinalOutput
    path_validation: ValidationReport
    output_validation: ValidationReport
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["steps"] = [step.to_dict() for step in self.steps]
        payload["final_output"] = self.final_output.to_dict()
        payload["path_validation"] = self.path_validation.to_dict()
        payload["output_validation"] = self.output_validation.to_dict()
        return payload
