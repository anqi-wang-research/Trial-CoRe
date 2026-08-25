from __future__ import annotations

from .schema import EXCLUSION_LABELS, INCLUSION_LABELS, STRONG_LABELS, FinalOutput, ValidationReport


def validate_path(path: list[str], required_actions: list[str], criterion_type: str, action_specs: dict) -> ValidationReport:
    del criterion_type
    errors: list[str] = []
    warnings: list[str] = []

    if not path:
        return ValidationReport(is_valid=False, errors=["Empty path."], score=0.0)

    if path[0] != "parse_criterion":
        errors.append("Path must start with parse_criterion.")
    if path[-1] != "finalize_output":
        errors.append("Path must end with finalize_output.")

    for idx, action in enumerate(path):
        if action not in action_specs:
            errors.append(f"Unknown action: {action}")
            continue
        if idx < len(path) - 1:
            next_action = path[idx + 1]
            if next_action not in action_specs[action].allowed_next:
                errors.append(f"Illegal transition: {action} -> {next_action}")
        if idx >= 2 and path[idx] == path[idx - 1] == path[idx - 2]:
            errors.append(f"Action repeated three times consecutively: {action}")

    for required in required_actions:
        if required not in path:
            errors.append(f"Missing required action: {required}")

    if "infer_label" in path and "assess_sufficiency" in path:
        if path.index("infer_label") < path.index("assess_sufficiency"):
            errors.append("infer_label cannot appear before assess_sufficiency.")
    if "infer_label" in path and "locate_patient_evidence" not in path:
        errors.append("infer_label cannot appear without locate_patient_evidence.")

    if "check_negation_scope" not in path and "check_negation_scope" in required_actions:
        warnings.append("Negation check required but absent.")

    score = max(0.0, 1.0 - 0.15 * len(errors) - 0.05 * len(warnings))
    return ValidationReport(is_valid=not errors, errors=errors, warnings=warnings, score=score)


def _to_final_output(final_output: FinalOutput | dict) -> FinalOutput:
    if isinstance(final_output, FinalOutput):
        return final_output
    if isinstance(final_output, dict):
        return FinalOutput(
            explanation=str(final_output.get("explanation", "")),
            evidence_sentence_ids=list(final_output.get("evidence_sentence_ids", []) or []),
            sufficiency=str(final_output.get("sufficiency", "insufficient")).strip().lower(),
            label=str(final_output.get("label", "not enough information")).strip().lower(),
            confidence=float(final_output.get("confidence", 0.0) or 0.0),
        )
    return FinalOutput(explanation="")


def validate_output(
    final_output: FinalOutput | dict,
    criterion_text: str,
    criterion_type: str,
    required_actions: list[str],
) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    output = _to_final_output(final_output)
    allowed_labels = INCLUSION_LABELS if criterion_type == "inclusion" else EXCLUSION_LABELS

    if output.label not in allowed_labels:
        errors.append(f"Invalid label for {criterion_type}: {output.label}")
    if not output.explanation.strip():
        errors.append("Explanation is empty.")
    if output.label in STRONG_LABELS and not output.evidence_sentence_ids:
        warnings.append("Strong conclusion without evidence sentence ids.")
    if output.sufficiency == "insufficient" and output.label in STRONG_LABELS:
        warnings.append("Insufficient evidence cannot produce a strong label.")
    if criterion_type == "inclusion" and output.label in {"excluded", "not excluded"}:
        errors.append("Exclusion label used for inclusion criterion.")
    if criterion_type == "exclusion" and output.label in {"included", "not included"}:
        errors.append("Inclusion label used for exclusion criterion.")

    lower_explanation = output.explanation.lower()
    if "no evidence" in lower_explanation and output.label in {"included", "excluded"}:
        errors.append("Explanation conflicts with strong label.")

    lowered_criterion = (criterion_text or "").lower()
    if "check_temporal_constraint" in required_actions and not any(
        token in lower_explanation for token in ["week", "month", "day", "before", "after", "within", "recent"]
    ):
        warnings.append("Temporal requirement not reflected in explanation.")
    if "check_numeric_threshold" in required_actions and not any(
        token in lower_explanation for token in [">", "<", ">=", "<=", "age", "ecog", "hemoglobin", "platelet", "bilirubin"]
    ):
        warnings.append("Numeric requirement not reflected in explanation.")
    if "check_treatment_history" in required_actions and not any(
        token in lower_explanation for token in ["therapy", "treatment", "line", "progress", "refractory", "relapse"]
    ):
        warnings.append("Treatment-history requirement not reflected in explanation.")
    if "active cns" in lowered_criterion and "cns" not in lower_explanation:
        warnings.append("CNS metastasis criterion not explicitly discussed in explanation.")

    score = max(0.0, 1.0 - 0.15 * len(errors) - 0.05 * len(warnings))
    return ValidationReport(is_valid=not errors, errors=errors, warnings=warnings, score=score)
