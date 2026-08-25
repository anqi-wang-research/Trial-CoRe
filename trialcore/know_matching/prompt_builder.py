from __future__ import annotations

import json


def build_path_generation_prompt(
    patient_text: str,
    trial_text: str,
    criterion_text: str,
    criterion_type: str,
    action_kb_text: str,
    n_paths: int,
) -> tuple[str, str]:
    schema = {
        "paths": [
            [
                "parse_criterion",
                "decompose_requirement",
                "locate_patient_evidence",
                "assess_sufficiency",
                "infer_label",
                "finalize_output",
            ]
        ]
    }
    system_prompt = (
        "You are a clinical trial eligibility planner. "
        "Return exactly one JSON object and nothing else. "
        "Do not include markdown, code fences, comments, or explanatory text. "
        "Use double-quoted JSON strings only. "
        "The top-level JSON must contain exactly one key: paths. "
        "paths must be a JSON array of action-name arrays. "
        "Each path MUST include: parse_criterion, locate_patient_evidence, assess_sufficiency, and finalize_output in this order. "
        "Only use action names allowed by the provided action knowledge."
    )
    user_prompt = (
        f"{action_kb_text}\n"
        "Output contract:\n"
        f"- Return exactly {n_paths} candidate paths when possible.\n"
        "- Return one JSON object only.\n"
        "- Do not wrap JSON in markdown.\n"
        "- Do not add prose before or after JSON.\n"
        "- Every path must be valid for the criterion type and required actions.\n\n"
        f"Patient note:\n{patient_text}\n\n"
        f"Trial info:\n{trial_text}\n\n"
        f"Criterion type: {criterion_type}\n"
        f"Criterion text: {criterion_text}\n\n"
        "Return JSON matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}"
    )
    return system_prompt, user_prompt


def build_trajectory_prompt(
    patient_text: str,
    trial_text: str,
    criterion_text: str,
    criterion_type: str,
    action_kb_text: str,
    selected_path: list[str],
) -> tuple[str, str]:
    allowed_labels = (
        ["included", "not included", "not enough information", "not applicable"]
        if criterion_type == "inclusion"
        else ["excluded", "not excluded", "not enough information", "not applicable"]
    )
    schema = {
        "steps": [
            {
                "action": "parse_criterion",
                "thought_summary": "brief factual summary",
                "observation": "brief observation grounded in patient/trial text",
                "evidence_sentence_ids": [0],
            }
        ],
        "final_output": {
            "explanation": "one concise explanation grounded in evidence",
            "evidence_sentence_ids": [0],
            "sufficiency": "sufficient",
            "label": allowed_labels[0],
            "confidence": 0.0,
        },
    }
    system_prompt = (
        "You are a clinical trial matching reasoner. "
        "Follow the provided path exactly, in the same order, without adding, skipping, or merging actions. "
        "Return exactly one JSON object and nothing else. "
        "Do not include markdown, code fences, comments, or explanatory text outside JSON. "
        "Use double-quoted JSON strings only. "
        "steps must contain one object per action in the provided path, in the same order. "
        "final_output must contain explanation, evidence_sentence_ids, sufficiency, label, and confidence."
    )
    user_prompt = (
        f"{action_kb_text}\n"
        "Execution contract:\n"
        "- Follow the provided path exactly.\n"
        "- steps length must equal the path length.\n"
        "- Each step.action must exactly match the corresponding path action.\n"
        f"- label must be one of: {', '.join(allowed_labels)}.\n"
        "- confidence must be a number between 0 and 1.\n"
        "- Return one JSON object only.\n"
        "- Do not wrap JSON in markdown.\n\n"
        f"Patient note:\n{patient_text}\n\n"
        f"Trial info:\n{trial_text}\n\n"
        f"Criterion type: {criterion_type}\n"
        f"Criterion text: {criterion_text}\n"
        f"Path: {json.dumps(selected_path, ensure_ascii=False)}\n\n"
        "Return JSON matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}"
    )
    return system_prompt, user_prompt


def build_group_trajectory_prompt(
    patient_text: str,
    trial_text: str,
    criteria: list[dict[str, str]],
    criterion_type: str,
) -> tuple[str, str]:
    allowed_labels = (
        ["included", "not included", "not enough information", "not applicable"]
        if criterion_type == "inclusion"
        else ["excluded", "not excluded", "not enough information", "not applicable"]
    )
    schema = {
        "results": [
            {
                "criterion_id": "0",
                "explanation": "one concise explanation grounded in patient/trial text",
                "evidence_sentence_ids": [0],
                "sufficiency": "sufficient",
                "label": allowed_labels[0],
                "confidence": 0.0,
            }
        ]
    }
    system_prompt = (
        "You are a clinical trial matching reasoner. "
        "You will evaluate ALL criteria in one pass and return exactly one JSON object. "
        "Do not include markdown, code fences, comments, or text outside JSON. "
        "Use double-quoted JSON strings only. "
        "Return one item per criterion in the input list. "
        "CRITICAL: You MUST output a result for EVERY criterion_id in the input list. Do not skip or omit any IDs. "
        "If a criterion is background info or lacks actionable logic, use label='not applicable'. "
        "Each item must include criterion_id, explanation, evidence_sentence_ids, sufficiency, label, and confidence."
    )
    user_prompt = (
        "Execution contract:\n"
        "- Evaluate all criteria in the provided list.\n"
        "- Do not skip criteria.\n"
        f"- label must be one of: {', '.join(allowed_labels)}.\n"
        "- confidence must be a number between 0 and 1.\n"
        "- Return one JSON object only.\n"
        "- Do not wrap JSON in markdown.\n\n"
        f"Patient note:\n{patient_text}\n\n"
        f"Trial info:\n{trial_text}\n\n"
        f"Criterion type: {criterion_type}\n"
        f"Criteria list:\n{json.dumps(criteria, ensure_ascii=False)}\n\n"
        "Return JSON matching this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}"
    )
    return system_prompt, user_prompt
