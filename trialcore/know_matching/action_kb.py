from __future__ import annotations

import re
from dataclasses import dataclass


BASE_ACTIONS = [
    "parse_criterion",
    "decompose_requirement",
    "locate_patient_evidence",
    "assess_sufficiency",
    "infer_label",
    "finalize_output",
]

ACTION_ORDER = [
    "parse_criterion",
    "decompose_requirement",
    "resolve_boolean_logic",
    "normalize_medical_terms",
    "locate_patient_evidence",
    "check_temporal_constraint",
    "check_numeric_threshold",
    "check_treatment_history",
    "check_negation_scope",
    "assess_sufficiency",
    "infer_label",
    "finalize_output",
]


@dataclass
class ActionSpec:
    name: str
    description: str
    allowed_next: list[str]
    required_for: list[str]


def get_action_specs() -> dict[str, ActionSpec]:
    return {
        "parse_criterion": ActionSpec(
            name="parse_criterion",
            description="Determine criterion type and summarize the core requirement.",
            allowed_next=["decompose_requirement"],
            required_for=["all"],
        ),
        "decompose_requirement": ActionSpec(
            name="decompose_requirement",
            description="Break the criterion into structured slots and constraints.",
            allowed_next=[
                "resolve_boolean_logic",
                "normalize_medical_terms",
                "locate_patient_evidence",
                "check_temporal_constraint",
                "check_numeric_threshold",
                "check_treatment_history",
                "check_negation_scope",
                "assess_sufficiency",
            ],
            required_for=["all"],
        ),
        "resolve_boolean_logic": ActionSpec(
            name="resolve_boolean_logic",
            description="Resolve and/or/not/unless style logic constraints.",
            allowed_next=[
                "normalize_medical_terms",
                "locate_patient_evidence",
                "check_temporal_constraint",
                "check_numeric_threshold",
                "check_treatment_history",
                "check_negation_scope",
                "assess_sufficiency",
            ],
            required_for=["boolean"],
        ),
        "normalize_medical_terms": ActionSpec(
            name="normalize_medical_terms",
            description="Normalize abbreviations, aliases, biomarkers, and cancer subtypes.",
            allowed_next=[
                "locate_patient_evidence",
                "check_temporal_constraint",
                "check_numeric_threshold",
                "check_treatment_history",
                "check_negation_scope",
                "assess_sufficiency",
            ],
            required_for=["medical_term"],
        ),
        "locate_patient_evidence": ActionSpec(
            name="locate_patient_evidence",
            description="Find relevant patient sentences and facts.",
            allowed_next=[
                "check_temporal_constraint",
                "check_numeric_threshold",
                "check_treatment_history",
                "check_negation_scope",
                "assess_sufficiency",
            ],
            required_for=["all"],
        ),
        "check_temporal_constraint": ActionSpec(
            name="check_temporal_constraint",
            description="Evaluate timing windows such as within/before/after recent weeks or months.",
            allowed_next=[
                "check_numeric_threshold",
                "check_treatment_history",
                "check_negation_scope",
                "assess_sufficiency",
            ],
            required_for=["temporal"],
        ),
        "check_numeric_threshold": ActionSpec(
            name="check_numeric_threshold",
            description="Compare numeric thresholds and inequality conditions.",
            allowed_next=["check_treatment_history", "check_negation_scope", "assess_sufficiency"],
            required_for=["numeric"],
        ),
        "check_treatment_history": ActionSpec(
            name="check_treatment_history",
            description="Check prior therapy, line of treatment, refractory, relapse, or progression requirements.",
            allowed_next=["check_negation_scope", "assess_sufficiency"],
            required_for=["treatment_history"],
        ),
        "check_negation_scope": ActionSpec(
            name="check_negation_scope",
            description="Resolve not/no/without/negative and exclusion triggers.",
            allowed_next=["assess_sufficiency"],
            required_for=["negation", "exclusion"],
        ),
        "assess_sufficiency": ActionSpec(
            name="assess_sufficiency",
            description="Decide whether evidence is sufficient for a strong conclusion.",
            allowed_next=["infer_label"],
            required_for=["all"],
        ),
        "infer_label": ActionSpec(
            name="infer_label",
            description="Produce the eligibility label consistent with the criterion type.",
            allowed_next=["finalize_output"],
            required_for=["all"],
        ),
        "finalize_output": ActionSpec(
            name="finalize_output",
            description="Return explanation, evidence sentence ids, sufficiency, label, and confidence.",
            allowed_next=[],
            required_for=["all"],
        ),
    }


def _contains(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def infer_required_actions(criterion_text: str, criterion_type: str) -> list[str]:
    text = (criterion_text or "").strip()
    required = list(BASE_ACTIONS)

    if _contains(r"\b(within|before|after|prior|recent|last|weeks?|months?|days?)\b", text):
        required.append("check_temporal_constraint")
    if _contains(r"(>=|<=|>|<|\bat least\b|\bless than\b|\bmore than\b|\becog\b|\bkps\b|\bage\b|\bhb\b|\bhemoglobin\b|\bplatelet\b|\bbilirubin\b)", text):
        required.append("check_numeric_threshold")
    if _contains(r"\b(prior therapy|line of therapy|lines of therapy|refractory|relapsed|progressed|failed|systemic therapy)\b", text):
        required.append("check_treatment_history")
    if _contains(r"\b(and|or|unless|either|neither)\b", text):
        required.append("resolve_boolean_logic")
    if _contains(r"\b(nsclc|non-small cell|pd-?l1|egfr|alk|her2|cns|mets?|metastases)\b", text):
        required.append("normalize_medical_terms")
    if criterion_type == "exclusion" or _contains(r"\b(no|not|without|negative|exclude|excluded|absence)\b", text):
        required.append("check_negation_scope")

    deduped = []
    for action in ACTION_ORDER:
        if action in required and action not in deduped:
            deduped.append(action)
    return deduped


def build_canonical_path(required_actions: list[str], criterion_type: str) -> list[str]:
    del criterion_type
    return [action for action in ACTION_ORDER if action in required_actions]


def build_action_knowledge_text(criterion_text: str, criterion_type: str, required_actions: list[str]) -> str:
    labels = (
        "included, not included, not enough information, not applicable"
        if criterion_type == "inclusion"
        else "excluded, not excluded, not enough information, not applicable"
    )
    specs = get_action_specs()
    definitions = "\n".join(
        f"- {name}: {specs[name].description}" for name in ACTION_ORDER if name in specs and name in required_actions
    )
    canonical = " -> ".join(build_canonical_path(required_actions, criterion_type))
    return (
        "Task: patient-to-trial criterion matching.\n"
        f"Criterion type: {criterion_type}\n"
        f"Criterion text: {criterion_text}\n"
        f"Allowed labels: {labels}\n"
        f"Required actions: {', '.join(required_actions)}\n"
        "Planning principles:\n"
        "- Start from parse_criterion.\n"
        "- Do not infer a label before assess_sufficiency.\n"
        "- Do not skip locate_patient_evidence.\n"
        "- Use temporal/numeric/treatment/negation checks when required.\n"
        "- End with finalize_output.\n"
        "Action definitions:\n"
        f"{definitions}\n"
        f"Canonical valid path example: {canonical}\n"
    )
