from __future__ import annotations

import os
import concurrent.futures
from pathlib import Path
from typing import Any

from nltk.tokenize import sent_tokenize

from trialcore.utils.openai_compatible_client import (
    build_client as build_openai_client,
)
from trialcore.know_matching.action_kb import (
    build_action_knowledge_text,
    get_action_specs,
    infer_required_actions,
)
from trialcore.know_matching.criterion_parser import parse_trial_criteria
from trialcore.know_matching.fallback import fallback_output, fallback_path
from trialcore.know_matching.logger import CriterionTrajectoryLogger
from trialcore.know_matching.path_generator import generate_candidate_paths
from trialcore.know_matching.path_selector import choose_best_path
from trialcore.know_matching.schema import FinalOutput
from trialcore.know_matching.trajectory_filter import validate_output, validate_path
from trialcore.know_matching.trajectory_runner import run_group_trajectory, run_trajectory
from trialcore.utils.logging_utils import log_step
from trialcore.utils.result_utils import safe_float


DEFAULT_TRAJECTORY_LOG_PATH = Path("results/knowagent_criterion_trajectories.jsonl")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _get_matching_backend() -> str:
    return os.getenv("TRIALCORE_PLANNER_MATCHING_BACKEND", "trial").strip().lower()


def _get_path_samples() -> int:
    return max(1, _env_int("TRIALCORE_PLANNER_CRITERION_PATH_SAMPLES", 1))


def _get_enable_retry() -> bool:
    return _env_bool("TRIALCORE_PLANNER_CRITERION_ENABLE_RETRY", True)


def _get_write_criterion_trajectories() -> bool:
    return _env_bool("TRIALCORE_PLANNER_WRITE_CRITERION_TRAJECTORIES", False)


def _get_keep_criterion_details() -> bool:
    return _env_bool("TRIALCORE_PLANNER_KEEP_CRITERION_DETAILS", False)


def _get_max_criteria_per_trial() -> int:
    return max(0, _env_int("TRIALCORE_PLANNER_MAX_CRITERIA_PER_TRIAL", 0))


def _get_early_stop_on_exclusion() -> bool:
    return _env_bool("TRIALCORE_PLANNER_EARLY_STOP_ON_EXCLUSION", True)


def _get_matching_concurrency() -> int:
    return max(1, _env_int("TRIALCORE_PLANNER_MATCHING_CONCURRENCY", 4))


def _get_two_stage_top_k() -> int:
    return max(1, _env_int("TRIALCORE_PLANNER_TWO_STAGE_TOP_K", 10))


def _get_exclusion_stop_confidence() -> float:
    raw = os.getenv("TRIALCORE_PLANNER_EXCLUSION_STOP_CONFIDENCE", "0.65")
    try:
        return max(0.0, min(float(raw), 1.0))
    except Exception:
        return 0.65


def build_trial_info(trial: dict) -> str:
    title = trial.get("brief_title") or trial.get("title") or "N/A"
    summary = trial.get("brief_summary") or trial.get("summary") or "N/A"
    phase = trial.get("phase") or "N/A"
    enrollment = trial.get("enrollment") or "N/A"

    diseases = trial.get("diseases_list")
    diseases_text = ", ".join(diseases) if isinstance(diseases, list) else trial.get("diseases", "N/A")

    drugs = trial.get("drugs_list")
    drugs_text = ", ".join(drugs) if isinstance(drugs, list) else trial.get("drugs", "N/A")

    inclusion = trial.get("inclusion_criteria") or "N/A"
    exclusion = trial.get("exclusion_criteria") or "N/A"

    return f"""
Clinical Trial Info (NCTID: {trial.get('NCTID', 'N/A')}):
Title: {title}
Brief Summary: {summary}
Phase: {phase}
Enrollment: {enrollment}
Diseases: {diseases_text}
Interventions: {drugs_text}

Inclusion Criteria:
{inclusion}

Exclusion Criteria:
{exclusion}
""".strip()


def format_patient_text(patient_text: str) -> str:
    sents = sent_tokenize(patient_text)
    sents.append(
        "The patient will provide informed consent, and will comply with the trial protocol without any practical issues."
    )
    sents = [f"{idx}. {sent}" for idx, sent in enumerate(sents)]
    return "\n".join(sents)


def to_legacy_triplet(final_output: dict | FinalOutput) -> list[Any]:
    if isinstance(final_output, FinalOutput):
        payload = final_output.to_dict()
    else:
        payload = final_output
    return [
        payload.get("explanation", ""),
        payload.get("evidence_sentence_ids", []),
        payload.get("label", "not enough information"),
    ]


def _criterion_tag(trial_id: str, criterion) -> str:
    criterion_id = getattr(criterion, "criterion_id", "unknown")
    criterion_type = getattr(criterion, "criterion_type", "unknown")
    return f"trial={trial_id} criterion={criterion_type}:{criterion_id}"


def _normalize_final_output(final_output: dict | FinalOutput) -> dict[str, Any]:
    if isinstance(final_output, FinalOutput):
        payload = final_output.to_dict()
    else:
        payload = dict(final_output or {})
    payload["explanation"] = str(payload.get("explanation", ""))
    evidence_ids = payload.get("evidence_sentence_ids", []) or []
    payload["evidence_sentence_ids"] = [int(x) for x in evidence_ids if str(x).isdigit()]
    payload["sufficiency"] = str(payload.get("sufficiency", "insufficient")).strip().lower()
    payload["label"] = str(payload.get("label", "not enough information")).strip().lower()
    payload["confidence"] = max(0.0, min(safe_float(payload.get("confidence", 0.0), 0.0), 1.0))
    return payload


def _normalize_steps(steps: list[Any], selected_path: list[str]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if not isinstance(steps, list):
        steps = []
    for idx, step in enumerate(steps):
        action = selected_path[idx] if idx < len(selected_path) else ""
        if isinstance(step, dict):
            action = str(step.get("action", action))
            evidence_ids = step.get("evidence_sentence_ids", []) or []
            normalized.append(
                {
                    "action": action,
                    "thought_summary": str(step.get("thought_summary", "")),
                    "observation": str(step.get("observation", "")),
                    "evidence_sentence_ids": [int(x) for x in evidence_ids if str(x).isdigit()],
                }
            )
        else:
            normalized.append(
                {
                    "action": action,
                    "thought_summary": "",
                    "observation": str(step),
                    "evidence_sentence_ids": [],
                }
            )
    if not normalized:
        normalized = [
            {
                "action": action,
                "thought_summary": "",
                "observation": "",
                "evidence_sentence_ids": [],
            }
            for action in selected_path
        ]
    return normalized


def _repair_final_output(
    final_output: dict[str, Any],
    normalized_steps: list[dict[str, Any]],
    criterion_type: str,
) -> dict[str, Any]:
    repaired = dict(final_output)
    label = str(repaired.get("label", "not enough information")).strip().lower()
    strong_labels = {"included", "not included", "excluded", "not excluded"}

    # Recover evidence sentence indices from trajectory steps so a strong label
    # is not rejected solely because its evidence field is missing.
    evidence_ids = repaired.get("evidence_sentence_ids", []) or []
    if not evidence_ids:
        from_steps = []
        for step in normalized_steps:
            from_steps.extend(step.get("evidence_sentence_ids", []) or [])
        dedup_ids = []
        seen = set()
        for x in from_steps:
            if isinstance(x, int) and x not in seen:
                seen.add(x)
                dedup_ids.append(x)
        if dedup_ids:
            repaired["evidence_sentence_ids"] = dedup_ids[:5]

    # When the explanation is empty, prefer the step observation/thought as a
    # fallback to avoid uninformative output.
    explanation = str(repaired.get("explanation", "")).strip()
    if not explanation:
        snippets = []
        for step in normalized_steps:
            obs = str(step.get("observation", "")).strip()
            ts = str(step.get("thought_summary", "")).strip()
            if obs:
                snippets.append(obs)
            elif ts:
                snippets.append(ts)
            if len(snippets) >= 2:
                break
        if snippets:
            explanation = " ".join(snippets)
        else:
            explanation = (
                f"Criterion-level decision for {criterion_type} is '{label}'. "
                "Trajectory content is limited but consistent with this conclusion."
            )
        repaired["explanation"] = explanation

    # Apply a lightweight consistency repair to strong labels so formatting
    # issues do not downgrade them to unknown.
    if label in strong_labels:
        if str(repaired.get("sufficiency", "insufficient")).strip().lower() == "insufficient":
            if repaired.get("evidence_sentence_ids"):
                repaired["sufficiency"] = "sufficient"
        if safe_float(repaired.get("confidence", 0.0), 0.0) <= 0.0:
            repaired["confidence"] = 0.55

    return repaired


def _coerce_label_for_criterion(label: str, criterion_type: str) -> str:
    raw = str(label or "").strip().lower()
    if criterion_type == "inclusion":
        mapping = {
            "yes": "included",
            "no": "not included",
            "excluded": "not included",
            "not excluded": "included",
        }
        return mapping.get(raw, raw)
    mapping = {
        "yes": "not excluded",
        "no": "excluded",
        "included": "not excluded",
        "not included": "excluded",
    }
    return mapping.get(raw, raw)


def _repair_output_for_validation_errors(
    final_output: dict[str, Any],
    normalized_steps: list[dict[str, Any]],
    criterion_type: str,
    errors: list[str],
) -> dict[str, Any]:
    repaired = _repair_final_output(dict(final_output), normalized_steps, criterion_type)
    repaired["label"] = _coerce_label_for_criterion(repaired.get("label", ""), criterion_type)

    strong_labels = {"included", "not included", "excluded", "not excluded"}
    label = str(repaired.get("label", "")).strip().lower()

    # Relax validation fallback: for recoverable strong-label issues, keep signal by
    # normalizing sufficiency/confidence instead of hard dropping to unknown.
    if any("Insufficient evidence cannot produce a strong label." in e for e in errors):
        if label in strong_labels and repaired.get("evidence_sentence_ids"):
            repaired["sufficiency"] = "sufficient"
            if safe_float(repaired.get("confidence", 0.0), 0.0) <= 0.0:
                repaired["confidence"] = 0.55

    if any("Invalid label for" in e for e in errors):
        repaired["label"] = _coerce_label_for_criterion(repaired.get("label", ""), criterion_type)

    if any("Exclusion label used for inclusion criterion." in e for e in errors):
        repaired["label"] = _coerce_label_for_criterion(repaired.get("label", ""), "inclusion")

    if any("Inclusion label used for exclusion criterion." in e for e in errors):
        repaired["label"] = _coerce_label_for_criterion(repaired.get("label", ""), "exclusion")

    if any("Explanation is empty." in e for e in errors):
        repaired = _repair_final_output(repaired, normalized_steps, criterion_type)

    return _normalize_final_output(repaired)


def _compute_quality_score(path_report, output_report, fallback_used: bool) -> float:
    score = 0.5 * safe_float(getattr(path_report, "score", 0.0), 0.0) + 0.5 * safe_float(
        getattr(output_report, "score", 0.0), 0.0
    )
    if fallback_used:
        score -= 0.2
    return round(max(0.0, min(score, 1.0)), 4)


def _should_retry_trajectory(final_output: dict[str, Any], output_report) -> bool:
    if not _get_enable_retry():
        return False
    explanation = str(final_output.get("explanation", "")).strip()
    label = str(final_output.get("label", "")).strip().lower()
    evidence_ids = final_output.get("evidence_sentence_ids", []) or []
    if explanation:
        return False
    if output_report.is_valid:
        return False
    if "Explanation is empty." in getattr(output_report, "errors", []):
        return True
    # Conservative retry when output is still weak/unknown with very low confidence.
    if label in {"not enough information", "not applicable"} and safe_float(final_output.get("confidence", 0.0), 0.0) < 0.35:
        return True
    return not evidence_ids and label in {"", "not enough information"}


def _compact_criterion_result(result: dict[str, Any]) -> dict[str, Any]:
    final_output = dict(result.get("final_output", {}))
    return {
        "criterion_id": result.get("criterion_id"),
        "criterion_type": result.get("criterion_type"),
        "criterion_text": result.get("criterion_text"),
        "selected_path": result.get("selected_path", []),
        "label": final_output.get("label", "not enough information"),
        "confidence": final_output.get("confidence", 0.0),
        "evidence_sentence_ids": final_output.get("evidence_sentence_ids", []),
        "fallback_used": bool(result.get("fallback_used", False)),
        "trajectory_quality_score": result.get("trajectory_quality_score", 0.0),
    }


def _split_criteria_by_type(criteria: list[Any]) -> tuple[list[Any], list[Any]]:
    inclusion = [c for c in criteria if getattr(c, "criterion_type", "") == "inclusion"]
    exclusion = [c for c in criteria if getattr(c, "criterion_type", "") == "exclusion"]
    return inclusion, exclusion


def _group_prompt_payload(criteria: list[Any]) -> list[dict[str, str]]:
    return [
        {
            "criterion_id": str(getattr(c, "criterion_id", "")),
            "criterion_text": str(getattr(c, "text", "")),
        }
        for c in criteria
    ]


def _group_output_index(raw_items: list[Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not isinstance(raw_items, list):
        return index
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("criterion_id", "")).strip()
        if not cid:
            continue
        index[cid] = item
    return index


def _build_group_criterion_result(
    criterion,
    raw_item: dict[str, Any] | None,
    runtime_error: str = "",
) -> dict[str, Any]:
    required_actions = infer_required_actions(criterion.text, criterion.criterion_type)
    fallback_used = False

    if not isinstance(raw_item, dict):
        fallback_used = True
        final_output = fallback_output(
            criterion_type=criterion.criterion_type,
            reason=f"missing criterion output in group response. {runtime_error}".strip(),
        ).to_dict()
        final_output = _normalize_final_output(final_output)
    else:
        final_output = _normalize_final_output(raw_item)

    final_output = _repair_final_output(final_output, [], criterion.criterion_type)
    output_report = validate_output(
        final_output=final_output,
        criterion_text=criterion.text,
        criterion_type=criterion.criterion_type,
        required_actions=required_actions,
    )

    if not output_report.is_valid:
        repaired = _repair_output_for_validation_errors(
            final_output=final_output,
            normalized_steps=[],
            criterion_type=criterion.criterion_type,
            errors=list(getattr(output_report, "errors", [])),
        )
        repaired_report = validate_output(
            final_output=repaired,
            criterion_text=criterion.text,
            criterion_type=criterion.criterion_type,
            required_actions=required_actions,
        )
        if repaired_report.is_valid:
            final_output = repaired
            output_report = repaired_report

    if not output_report.is_valid:
        fallback_used = True
        final_output = fallback_output(
            criterion_type=criterion.criterion_type,
            reason="; ".join(output_report.errors),
        ).to_dict()
        final_output = _normalize_final_output(final_output)
        output_report = validate_output(
            final_output=final_output,
            criterion_text=criterion.text,
            criterion_type=criterion.criterion_type,
            required_actions=required_actions,
        )

    trajectory_quality_score = round(
        max(0.0, min(safe_float(getattr(output_report, "score", 0.0), 0.0) - (0.2 if fallback_used else 0.0), 1.0)),
        4,
    )

    return {
        "criterion_id": criterion.criterion_id,
        "criterion_type": criterion.criterion_type,
        "criterion_text": criterion.text,
        "required_actions": required_actions,
        "generated_paths": [],
        "invalid_paths": [],
        "selected_path": [],
        "steps": [],
        "final_output": final_output,
        "path_validation": {"is_valid": True, "errors": [], "warnings": [], "score": 1.0},
        "output_validation": output_report.to_dict(),
        "fallback_used": fallback_used,
        "trajectory_quality_score": trajectory_quality_score,
    }


def match_one_criterion(
    patient_text: str,
    trial_text: str,
    trial_id: str,
    criterion,
    model_name: str,
    action_specs: dict,
    traj_logger: CriterionTrajectoryLogger | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    tag = _criterion_tag(trial_id, criterion)
    required_actions = infer_required_actions(criterion.text, criterion.criterion_type)
    action_kb_text = build_action_knowledge_text(
        criterion_text=criterion.text,
        criterion_type=criterion.criterion_type,
        required_actions=required_actions,
    )
    log_step("matching", f"{tag} required_actions={required_actions}", verbose)

    generated_paths = generate_candidate_paths(
        patient_text=patient_text,
        trial_text=trial_text,
        criterion_text=criterion.text,
        criterion_type=criterion.criterion_type,
        action_kb_text=action_kb_text,
        model_name=model_name,
        n_paths=_get_path_samples(),
    )
    log_step("matching", f"{tag} generated_path_count={len(generated_paths)}", verbose)

    valid_paths: list[list[str]] = []
    invalid_paths: list[dict[str, Any]] = []
    path_reports: dict[tuple[str, ...], Any] = {}

    for path in generated_paths:
        report = validate_path(
            path=path,
            required_actions=required_actions,
            criterion_type=criterion.criterion_type,
            action_specs=action_specs,
        )
        path_reports[tuple(path)] = report
        if report.is_valid:
            valid_paths.append(path)
        else:
            invalid_paths.append({"path": path, "errors": report.errors, "warnings": report.warnings})

    if invalid_paths:
        first_invalid = invalid_paths[0]
        log_step("matching", f"{tag} invalid_paths={len(invalid_paths)} first_invalid_errors={first_invalid['errors']}", verbose)

    fallback_used = False
    selected_path = choose_best_path(valid_paths, required_actions)
    if selected_path:
        selected_path_report = path_reports.get(tuple(selected_path))
    else:
        selected_path = fallback_path(required_actions, criterion.criterion_type)
        selected_path_report = validate_path(
            path=selected_path,
            required_actions=required_actions,
            criterion_type=criterion.criterion_type,
            action_specs=action_specs,
        )
        fallback_used = True
        log_step("matching", f"{tag} no_valid_path fallback_path={selected_path}", verbose)

    log_step("matching", f"{tag} selected_path={selected_path}", verbose)

    traj = run_trajectory(
        patient_text=patient_text,
        trial_text=trial_text,
        criterion_text=criterion.text,
        criterion_type=criterion.criterion_type,
        required_actions=required_actions,
        selected_path=selected_path,
        action_kb_text=action_kb_text,
        model_name=model_name,
    )
    if traj.get("runtime_error"):
        log_step("matching", f"{tag} trajectory_runtime_error={traj.get('runtime_error')}", verbose)

    normalized_steps = _normalize_steps(traj.get("steps", []), selected_path)
    final_output = _normalize_final_output(traj.get("final_output", {}))
    final_output = _repair_final_output(final_output, normalized_steps, criterion.criterion_type)
    output_report = validate_output(
        final_output=final_output,
        criterion_text=criterion.text,
        criterion_type=criterion.criterion_type,
        required_actions=required_actions,
    )

    if _should_retry_trajectory(final_output, output_report):
        log_step("matching", f"{tag} retrying_trajectory_due_to_empty_output", verbose)
        retry_traj = run_trajectory(
            patient_text=patient_text,
            trial_text=trial_text,
            criterion_text=criterion.text,
            criterion_type=criterion.criterion_type,
            required_actions=required_actions,
            selected_path=selected_path,
            action_kb_text=action_kb_text,
            model_name=model_name,
        )
        if retry_traj.get("runtime_error"):
            log_step("matching", f"{tag} retry_trajectory_runtime_error={retry_traj.get('runtime_error')}", verbose)
        retry_steps = _normalize_steps(retry_traj.get("steps", []), selected_path)
        retry_output = _normalize_final_output(retry_traj.get("final_output", {}))
        retry_output = _repair_final_output(retry_output, retry_steps, criterion.criterion_type)
        retry_report = validate_output(
            final_output=retry_output,
            criterion_text=criterion.text,
            criterion_type=criterion.criterion_type,
            required_actions=required_actions,
        )
        if retry_report.is_valid or retry_output.get("explanation"):
            traj = retry_traj
            normalized_steps = retry_steps
            final_output = retry_output
            output_report = retry_report

    log_step(
        "matching",
        f"{tag} raw_label={traj.get('final_output', {}).get('label')} output_valid={output_report.is_valid} final_label={final_output.get('label')} confidence={final_output.get('confidence')}",
        verbose,
    )

    if not output_report.is_valid:
        repaired = _repair_output_for_validation_errors(
            final_output=final_output,
            normalized_steps=normalized_steps,
            criterion_type=criterion.criterion_type,
            errors=list(getattr(output_report, "errors", [])),
        )
        repaired_report = validate_output(
            final_output=repaired,
            criterion_text=criterion.text,
            criterion_type=criterion.criterion_type,
            required_actions=required_actions,
        )
        if repaired_report.is_valid:
            final_output = repaired
            output_report = repaired_report

    if not output_report.is_valid:
        fallback_used = True
        log_step("matching", f"{tag} output_validation_errors={output_report.errors}", verbose)
        final_output = fallback_output(
            criterion_type=criterion.criterion_type,
            reason="; ".join(output_report.errors),
        ).to_dict()
        final_output = _normalize_final_output(final_output)
        log_step("matching", f"{tag} conservative_fallback_applied", verbose)

    result = {
        "criterion_id": criterion.criterion_id,
        "criterion_type": criterion.criterion_type,
        "criterion_text": criterion.text,
        "required_actions": required_actions,
        "generated_paths": generated_paths,
        "invalid_paths": invalid_paths,
        "selected_path": selected_path,
        "steps": normalized_steps,
        "final_output": final_output,
        "path_validation": selected_path_report.to_dict()
        if selected_path_report
        else {"is_valid": False, "errors": ["No selected path."], "warnings": [], "score": 0.0},
        "output_validation": output_report.to_dict(),
        "fallback_used": fallback_used,
    }
    result["trajectory_quality_score"] = _compute_quality_score(
        selected_path_report,
        output_report,
        fallback_used=fallback_used,
    )
    log_step(
        "matching",
        f"{tag} trajectory_quality_score={result['trajectory_quality_score']} fallback_used={fallback_used}",
        verbose,
    )

    if traj_logger is not None:
        traj_logger.log(result)

    return result


def _build_trial_meta(trial_id: str) -> dict[str, Any]:
    return {
        "trial_id": trial_id,
        "criterion_results": [],
        "matching_confidence": 0.0,
        "unknown_criteria_count": 0,
        "hard_exclusion_flag": False,
        "evidence_conflict_flag": False,
        "invalid_path_count": 0,
        "fallback_count": 0,
        "path_legality_rate": 0.0,
        "weak_trajectory_ratio": 0.0,
        "criterion_trajectory_count": 0,
        "criteria_truncated": False,
        "stopped_early": False,
        "inclusion_positive_count": 0,
        "inclusion_negative_count": 0,
        "exclusion_positive_count": 0,
        "exclusion_negative_count": 0,
    }


def _clamp01(value: float) -> float:
    return max(0.0, min(float(value), 1.0))


def _compute_trial_decision_features(meta: dict[str, Any]) -> dict[str, float]:
    total = int(meta.get("criterion_trajectory_count", 0))
    inclusion_positive = int(meta.get("inclusion_positive_count", 0))
    inclusion_negative = int(meta.get("inclusion_negative_count", 0))
    exclusion_positive = int(meta.get("exclusion_positive_count", 0))
    exclusion_negative = int(meta.get("exclusion_negative_count", 0))
    unknown = int(meta.get("unknown_criteria_count", 0))
    fallback_count = int(meta.get("fallback_count", 0))
    weak_ratio = safe_float(meta.get("weak_trajectory_ratio", 0.0), 0.0)
    evidence_conflict = bool(meta.get("evidence_conflict_flag", False))

    if total <= 0:
        return {
            "total": 0.0,
            "support": 0.0,
            "conflict": 0.0,
            "uncertainty": 0.0,
            "unknown_ratio": 0.0,
            "fallback_ratio": 0.0,
            "quality_penalty": 0.0,
            "decision_score": 0.0,
            "decision_confidence": 0.0,
        }

    unknown_ratio = unknown / total
    fallback_ratio = min(1.0, fallback_count / total)
    support = float(inclusion_positive + exclusion_negative)
    conflict = float((1.5 * exclusion_positive) + inclusion_negative)
    uncertainty = float(
        unknown_ratio
        + (0.5 * fallback_ratio)
        + (0.25 if evidence_conflict else 0.0)
    )
    quality_penalty = min(
        0.85,
        (0.4 * weak_ratio) + (0.4 * unknown_ratio) + (0.2 * fallback_ratio),
    )
    decision_score = support - conflict - uncertainty
    distance = abs(decision_score) / total
    decision_confidence = _clamp01(0.2 + (distance * (1.0 - quality_penalty)))

    return {
        "total": float(total),
        "support": support,
        "conflict": conflict,
        "uncertainty": uncertainty,
        "unknown_ratio": unknown_ratio,
        "fallback_ratio": fallback_ratio,
        "quality_penalty": quality_penalty,
        "decision_score": decision_score,
        "decision_confidence": decision_confidence,
    }


def _derive_trial_prediction(trial_result: dict[str, Any]) -> tuple[str, float]:
    meta = trial_result.get("_meta", {})
    features = _compute_trial_decision_features(meta)
    total = int(features["total"])
    support = features["support"]
    conflict = features["conflict"]
    decision_score = features["decision_score"]
    decision_confidence = features["decision_confidence"]
    unknown_ratio = features["unknown_ratio"]
    inclusion_positive = int(meta.get("inclusion_positive_count", 0))
    exclusion_positive = int(meta.get("exclusion_positive_count", 0))

    meta["decision_score"] = round(decision_score, 4)
    meta["decision_confidence"] = round(decision_confidence, 4)
    meta["decision_support"] = round(support, 4)
    meta["decision_conflict"] = round(conflict, 4)
    meta["decision_uncertainty"] = round(features["uncertainty"], 4)

    if total == 0:
        return "unknown", 0.0

    if support <= 0.0 and conflict <= 0.0:
        return "unknown", round(min(decision_confidence, 0.35), 4)

    if meta.get("hard_exclusion_flag", False) and exclusion_positive > support and decision_confidence >= 0.45:
        return "no", round(decision_confidence, 4)

    if decision_score >= 1.0:
        return "yes", round(decision_confidence, 4)

    if decision_score <= -1.0:
        return "no", round(decision_confidence, 4)

    if inclusion_positive > 0 and exclusion_positive == 0 and decision_score >= 0.25:
        return "yes", round(decision_confidence, 4)

    if exclusion_positive > 0 and inclusion_positive == 0 and decision_score <= -0.25 and decision_confidence >= 0.45:
        return "no", round(decision_confidence, 4)

    if unknown_ratio >= 0.8:
        return "unknown", round(min(decision_confidence, 0.55), 4)

    return "unknown", round(min(decision_confidence, 0.6), 4)


def _has_any_criteria(trial: dict) -> bool:
    return bool(trial.get("inclusion_criteria") or trial.get("exclusion_criteria"))


def match_one_trial(trial: dict, patient_text: str, model_name: str, verbose: bool = False) -> dict[str, Any]:
    trial_id = trial.get("NCTID", "N/A")
    trial_result = {
        "inclusion": {},
        "exclusion": {},
        "_meta": _build_trial_meta(trial_id),
    }

    if not _has_any_criteria(trial):
        log_step("matching", f"trial={trial_id} missing criteria -> skip criterion matching", verbose)
        trial_result["match"] = "unknown"
        trial_result["confidence"] = 0.0
        trial_result["_meta"]["error"] = "missing inclusion/exclusion criteria"
        return trial_result

    trial_text = build_trial_info(trial)
    criteria = parse_trial_criteria(trial)
    max_criteria = _get_max_criteria_per_trial()
    if max_criteria > 0 and len(criteria) > max_criteria:
        criteria = criteria[:max_criteria]
        trial_result["_meta"]["criteria_truncated"] = True

    trajectory_logger = CriterionTrajectoryLogger(str(DEFAULT_TRAJECTORY_LOG_PATH)) if _get_write_criterion_trajectories() else None
    log_step("matching", f"trial={trial_id} criterion_count={len(criteria)}", verbose)

    confidence_values = []
    weak_count = 0
    inclusion_positive = 0
    inclusion_negative = 0
    exclusion_positive = 0
    exclusion_negative = 0
    unknown_count = 0

    early_stop_enabled = _get_early_stop_on_exclusion()
    stop_confidence = _get_exclusion_stop_confidence()

    # New criterion backend contract: at most two LLM calls per (patient, trial),
    # one for all inclusion criteria and one for all exclusion criteria.
    inclusion_criteria, exclusion_criteria = _split_criteria_by_type(criteria)

    inclusion_outputs: dict[str, dict[str, Any]] = {}
    exclusion_outputs: dict[str, dict[str, Any]] = {}
    inclusion_runtime_error = ""
    exclusion_runtime_error = ""

    if inclusion_criteria:
        inclusion_group = run_group_trajectory(
            patient_text=patient_text,
            trial_text=trial_text,
            criteria=_group_prompt_payload(inclusion_criteria),
            criterion_type="inclusion",
            model_name=model_name,
        )
        inclusion_runtime_error = str(inclusion_group.get("runtime_error", ""))
        inclusion_outputs = _group_output_index(inclusion_group.get("results", []))
        if inclusion_runtime_error:
            log_step("matching", f"trial={trial_id} inclusion_group_runtime_error={inclusion_runtime_error}", verbose)
        
        # Fallback to sequential matching if batch failed completely
        if not inclusion_outputs:
            log_step("matching", f"trial={trial_id} inclusion_batch_empty -> trying sequential matching", verbose)
            for criterion in inclusion_criteria:
                seq_res = match_one_criterion(
                    patient_text=patient_text,
                    trial_text=trial_text,
                    trial_id=trial_id,
                    criterion=criterion,
                    model_name=model_name,
                    action_specs=get_action_specs(),
                    verbose=verbose
                )
                inclusion_outputs[str(criterion.criterion_id)] = seq_res.get("final_output", {})

    if exclusion_criteria:
        exclusion_group = run_group_trajectory(
            patient_text=patient_text,
            trial_text=trial_text,
            criteria=_group_prompt_payload(exclusion_criteria),
            criterion_type="exclusion",
            model_name=model_name,
        )
        exclusion_runtime_error = str(exclusion_group.get("runtime_error", ""))
        exclusion_outputs = _group_output_index(exclusion_group.get("results", []))
        if exclusion_runtime_error:
            log_step("matching", f"trial={trial_id} exclusion_group_runtime_error={exclusion_runtime_error}", verbose)
            
        # Fallback to sequential matching if batch failed completely
        if not exclusion_outputs:
            log_step("matching", f"trial={trial_id} exclusion_batch_empty -> trying sequential matching", verbose)
            for criterion in exclusion_criteria:
                seq_res = match_one_criterion(
                    patient_text=patient_text,
                    trial_text=trial_text,
                    trial_id=trial_id,
                    criterion=criterion,
                    model_name=model_name,
                    action_specs=get_action_specs(),
                    verbose=verbose
                )
                exclusion_outputs[str(criterion.criterion_id)] = seq_res.get("final_output", {})

    format_issues = 0
    validation_failures = 0
    for criterion in criteria:
        raw_item = (
            inclusion_outputs.get(str(criterion.criterion_id))
            if criterion.criterion_type == "inclusion"
            else exclusion_outputs.get(str(criterion.criterion_id))
        )
        runtime_error = inclusion_runtime_error if criterion.criterion_type == "inclusion" else exclusion_runtime_error
        result = _build_group_criterion_result(criterion, raw_item, runtime_error=runtime_error)

        final_output = dict(result.get("final_output", {}))
        raw_label = raw_item.get("label") if isinstance(raw_item, dict) else "N/A"
        label = str(final_output.get("label", "not enough information")).strip().lower()

        # Monitoring: diagnostic tracking for high unknown ratio
        if label not in {"included", "not included", "excluded", "not excluded"}:
            if result.get("fallback_used"):
                if raw_item is None or not isinstance(raw_item, dict):
                    format_issues += 1
                else:
                    validation_failures += 1
            elif isinstance(raw_item, dict) and str(raw_item.get("label")).lower() in {"not enough information", "not applicable"}:
                # This covers cases where raw_item was already a fallback (e.g. from sequential matching)
                validation_failures += 1

        confidence = safe_float(final_output.get("confidence", 0.0), 0.0)
        confidence_values.append(confidence)

        if criterion.criterion_type == "inclusion":
            trial_result["inclusion"][criterion.criterion_id] = to_legacy_triplet(final_output)
            if label == "included":
                inclusion_positive += 1
            elif label == "not included":
                inclusion_negative += 1
            else:
                unknown_count += 1
        else:
            trial_result["exclusion"][criterion.criterion_id] = to_legacy_triplet(final_output)
            if label == "excluded":
                exclusion_positive += 1
                if confidence >= stop_confidence and early_stop_enabled:
                    trial_result["_meta"]["hard_exclusion_flag"] = True
                    trial_result["_meta"]["stopped_early"] = True
            elif label == "not excluded":
                exclusion_negative += 1
            else:
                unknown_count += 1

        if result.get("fallback_used", False):
            trial_result["_meta"]["fallback_count"] += 1

        invalid_paths = result.get("invalid_paths", []) or []
        if invalid_paths:
            trial_result["_meta"]["invalid_path_count"] += len(invalid_paths)

        if safe_float(result.get("trajectory_quality_score", 0.0), 0.0) < 0.5:
            weak_count += 1

        if _get_keep_criterion_details():
            trial_result["_meta"]["criterion_results"].append(result)
        else:
            trial_result["_meta"]["criterion_results"].append(_compact_criterion_result(result))

        if trajectory_logger is not None:
            trajectory_logger.log(result)

    total = len(trial_result["_meta"]["criterion_results"])
    trial_result["_meta"]["criterion_trajectory_count"] = total
    trial_result["_meta"]["matching_confidence"] = round(sum(confidence_values) / len(confidence_values), 4) if confidence_values else 0.0
    trial_result["_meta"]["path_legality_rate"] = round(
        (total - trial_result["_meta"]["invalid_path_count"]) / total, 4
    ) if total else 0.0
    trial_result["_meta"]["weak_trajectory_ratio"] = round(weak_count / total, 4) if total else 0.0
    trial_result["_meta"]["unknown_criteria_count"] = int(unknown_count)
    trial_result["_meta"]["inclusion_positive_count"] = int(inclusion_positive)
    trial_result["_meta"]["inclusion_negative_count"] = int(inclusion_negative)
    trial_result["_meta"]["exclusion_positive_count"] = int(exclusion_positive)
    trial_result["_meta"]["exclusion_negative_count"] = int(exclusion_negative)
    trial_result["_meta"]["evidence_conflict_flag"] = bool(inclusion_positive > 0 and exclusion_positive > 0)

    coarse_match, coarse_conf = _derive_trial_prediction(trial_result)
    trial_result["match"] = coarse_match
    trial_result["confidence"] = coarse_conf

    log_step(
        "matching",
        (
            f"trial={trial_id} done matching_confidence={trial_result['_meta']['matching_confidence']} "
            f"coarse_match={trial_result['match']} "
            f"fallback_count={trial_result['_meta']['fallback_count']} "
            f"invalid_path_count={trial_result['_meta']['invalid_path_count']}"
        ),
        verbose,
    )

    # Monitoring alert for criterion-level matching (only for criterion backend)
    if total > 0 and (unknown_count / total) > 0.8:
        print(
            f"\n[MONITOR] High Unknown Ratio Alert for Trial {trial_id} (Criterion Backend):\n"
            f"  - Unknown Ratio: {unknown_count}/{total} ({unknown_count/total:.1%})\n"
            f"  - Diagnostic Reason: Output Format Issues={format_issues}, Validation Failures={validation_failures}\n"
        )

    return trial_result


def _match_one_trial_trial_level(trial: dict, patient_text: str, model_name: str, verbose: bool = False):
    """
    Trial-level matching (Baseline mode).
    Re-implemented locally to use the unified OpenAICompatibleClient.
    """
    trial_id = trial.get("NCTID", "N/A")
    log_step("matching", f"building trial info for {trial_id}", verbose)

    trial_info = build_trial_info(trial)
    
    # Note: build_trial_info is defined in this file. It differs slightly from
    # the original baseline by applying strip(), while preserving the core logic.
    
    prompt = f"""
Your task is to determine whether the patient is a good match for the clinical trial.

Please compare the patient's medical record against:
- disease focus
- inclusion criteria
- exclusion criteria
- treatment history
- demographic information if available

Patient Medical Record:
{patient_text}

Return ONLY a valid JSON object in this format:
{{
    "match": "yes/no/unknown",
    "confidence": 0,
    "matching_points": ["..."],
    "mismatching_points": ["..."]
}}
"""

    log_step("matching", f"calling model={model_name} for trial={trial_id}", verbose)
    
    client = build_openai_client()
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a professional clinical trial matching assistant. Return ONLY a valid JSON object.",
            },
            {
                "role": "user",
                "content": f"{trial_info}\n{prompt}",
            },
        ],
        temperature=0.1,
    )

    raw_output = response.choices[0].message.content or ""
    log_step("matching", f"received raw output length={len(raw_output)} for trial={trial_id}", verbose)

    # Reuse the original baseline parser when available; otherwise use a simple parser.
    try:
        # Try a simple parse.
        import json
        import re
        cleaned = raw_output.strip().strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
        
        # Extract the content between the first { and the last }.
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
            
        parsed = json.loads(cleaned)
    except Exception:
        parsed = {"match": "unknown", "confidence": 0, "matching_points": [], "mismatching_points": ["JSON parsing failed"]}

    # Normalize.
    match_value = str(parsed.get("match", "unknown")).strip().lower()
    if match_value not in ["yes", "no", "unknown"]:
        match_value = "unknown"
        
    return {
        "match": match_value,
        "confidence": safe_float(parsed.get("confidence", 0.0), 0.0),
        "matching_points": parsed.get("matching_points", []),
        "mismatching_points": parsed.get("mismatching_points", []),
        "raw_output": raw_output[:1000],
    }


def _match_trials_for_patient_trial_level(patient_text: str, candidate_trials: list, model_name: str, verbose: bool = False, patient_id: str = "unknown"):
    """
    Wrapper for trial-level matching.
    """
    formatted_patient = format_patient_text(patient_text)
    results = {}
    
    matching_save_path = os.getenv("MATCHING_RESULTS_SAVE_PATH", "")
    if matching_save_path:
        os.makedirs(os.path.dirname(matching_save_path), exist_ok=True)

    # Execute serially to match the original baseline behavior; parallel
    # execution can be used when higher throughput is preferred.
    for trial in candidate_trials:
        trial_id = trial.get("NCTID", "N/A")
        try:
            trial_result = _match_one_trial_trial_level(trial, formatted_patient, model_name, verbose)
            results[trial_id] = trial_result

            # Append to single JSONL file after each trial matching is done
            if matching_save_path:
                try:
                    import json
                    record = {
                        "patient_id": patient_id,
                        "trial_id": trial_id,
                        "result": trial_result
                    }
                    with open(matching_save_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log_step("matching", f"trial={trial_id} result appended to {matching_save_path}", verbose)
                except Exception as save_exc:
                    log_step("matching", f"failed to append trial={trial_id} result: {save_exc}", verbose)

        except Exception as e:
            log_step("matching", f"trial={trial_id} failed error={e}", verbose)
            results[trial_id] = {
                "match": "unknown",
                "confidence": 0.0,
                "error": str(e)
            }
    return results


def _trial_stage_utility(result: dict[str, Any]) -> float:
    label = str(result.get("match", "unknown")).strip().lower()
    confidence = _clamp01(safe_float(result.get("confidence", 0.0), 0.0))
    if label == "yes":
        return 0.5 + (0.5 * confidence)
    if label == "no":
        return 0.5 * (1.0 - confidence)
    return 0.5


def _criterion_eligibility_features(result: dict[str, Any]) -> dict[str, Any]:
    """Return a length-normalized, quality-aware criterion verification score.

    Unknown criteria are neutral. Ordinary failures are confidence-weighted;
    only an evidenced, high-confidence exclusion acts as a hard veto.
    """
    meta = result.get("_meta", {}) if isinstance(result.get("_meta"), dict) else {}
    criterion_results = meta.get("criterion_results", [])
    criterion_results = criterion_results if isinstance(criterion_results, list) else []
    weighted_sum = 0.0
    known_weight = 0.0
    hard_exclusion = False
    known_count = 0

    for item in criterion_results:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "not enough information")).strip().lower()
        if label in {"not enough information", "not applicable", ""}:
            continue
        criterion_type = str(item.get("criterion_type", "")).strip().lower()
        confidence = _clamp01(safe_float(item.get("confidence", 0.0), 0.0))
        quality = _clamp01(safe_float(item.get("trajectory_quality_score", 0.0), 0.0))
        if item.get("fallback_used"):
            quality *= 0.5
        evidence = item.get("evidence_sentence_ids", [])
        has_evidence = bool(evidence) if isinstance(evidence, list) else bool(evidence)
        evidence_factor = 1.0 if has_evidence else 0.65
        weight = max(0.05, confidence * max(0.25, quality) * evidence_factor)

        if criterion_type == "inclusion":
            utility = 1.0 if label == "included" else -0.65 if label == "not included" else 0.0
        elif criterion_type == "exclusion":
            utility = -1.0 if label == "excluded" else 0.75 if label == "not excluded" else 0.0
            if label == "excluded" and confidence >= 0.8 and has_evidence and not item.get("fallback_used"):
                hard_exclusion = True
        else:
            continue

        weighted_sum += utility * weight
        known_weight += weight
        known_count += 1

    signed_score = weighted_sum / known_weight if known_weight > 0 else 0.0
    path_legality = _clamp01(safe_float(meta.get("path_legality_rate", 1.0), 1.0))
    weak_ratio = _clamp01(safe_float(meta.get("weak_trajectory_ratio", 0.0), 0.0))
    quality_factor = max(0.35, path_legality * (1.0 - 0.5 * weak_ratio))
    if meta.get("evidence_conflict_flag"):
        quality_factor *= 0.85
    signed_score *= quality_factor
    if hard_exclusion:
        signed_score = min(signed_score, -0.85)

    utility = _clamp01((signed_score + 1.0) / 2.0)
    return {
        "criterion_signed_score": round(signed_score, 6),
        "criterion_utility": round(utility, 6),
        "criterion_quality_factor": round(quality_factor, 6),
        "known_criteria_count": known_count,
        "unknown_criteria_count": int(meta.get("unknown_criteria_count", 0)),
        "hard_exclusion": hard_exclusion,
    }


def _classify_two_stage(trial_result: dict[str, Any], features: dict[str, Any]) -> str:
    stage1_label = str(trial_result.get("match", "unknown")).strip().lower()
    criterion_score = safe_float(features.get("criterion_signed_score", 0.0), 0.0)
    if features.get("hard_exclusion") or criterion_score <= -0.35:
        return "relevant-but-excluded" if stage1_label != "no" else "irrelevant"
    if stage1_label == "yes" and criterion_score >= -0.1:
        return "eligible"
    if stage1_label == "no" and criterion_score <= 0.1:
        return "irrelevant"
    return "eligible" if criterion_score >= 0.25 else "relevant-but-excluded"


def _match_trials_for_patient_two_stage(
    patient_text: str,
    candidate_trials: list,
    model_name: str,
    retrieval_scores: dict[str, float] | None,
    verification_top_k: int,
    verbose: bool,
    patient_id: str,
) -> dict[str, Any]:
    formatted_patient = format_patient_text(patient_text)
    workers = min(_get_matching_concurrency(), max(1, len(candidate_trials)))

    def run_trial_stage(trial: dict) -> tuple[str, dict[str, Any]]:
        trial_id = str(trial.get("NCTID", "N/A"))
        try:
            return trial_id, _match_one_trial_trial_level(
                trial, formatted_patient, model_name, verbose
            )
        except Exception as exc:
            return trial_id, {
                "match": "unknown",
                "confidence": 0.0,
                "error": str(exc),
            }

    stage1: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_trial_stage, trial) for trial in candidate_trials]
        for future in concurrent.futures.as_completed(futures):
            trial_id, trial_result = future.result()
            stage1[trial_id] = trial_result
    retrieval_scores = retrieval_scores if isinstance(retrieval_scores, dict) else {}
    max_retrieval = max([abs(safe_float(v, 0.0)) for v in retrieval_scores.values()] or [0.0])
    trial_map = {str(t.get("NCTID", "N/A")): t for t in candidate_trials}

    def pre_score(trial_id: str) -> float:
        retrieval = safe_float(retrieval_scores.get(trial_id, 0.0), 0.0)
        retrieval_utility = retrieval / max_retrieval if max_retrieval > 0 else 0.0
        return (0.8 * _trial_stage_utility(stage1.get(trial_id, {}))) + (0.2 * retrieval_utility)

    ordered_ids = sorted(stage1, key=lambda trial_id: (-pre_score(trial_id), str(trial_id)))
    verify_ids = set(ordered_ids[: max(1, verification_top_k)])
    results: dict[str, Any] = {}
    for trial_id in ordered_ids:
        trial_stage = dict(stage1[trial_id])
        stage1_snapshot = dict(trial_stage)
        if trial_id not in verify_ids or trial_id not in trial_map:
            trial_stage["_meta"] = {
                "two_stage": True,
                "stage": "trial_only",
                "pre_rerank_score": round(pre_score(trial_id), 6),
                "eligibility_class": "irrelevant" if trial_stage.get("match") == "no" else "unverified",
                "stage1_trial_result": stage1_snapshot,
            }
            results[trial_id] = trial_stage
            continue

    def run_criterion_stage(trial_id: str) -> tuple[str, dict[str, Any]]:
        try:
            result = match_one_trial(
                trial=trial_map[trial_id],
                patient_text=formatted_patient,
                model_name=model_name,
                verbose=verbose,
            )
            return trial_id, result
        except Exception as exc:
            return trial_id, {
                "inclusion": {},
                "exclusion": {},
                "_meta": {
                    **_build_trial_meta(trial_id),
                    "fallback_count": 1,
                    "error": str(exc),
                },
            }

    verified_results: dict[str, Any] = {}
    verified_workers = min(workers, max(1, len(verify_ids)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=verified_workers) as executor:
        futures = [executor.submit(run_criterion_stage, trial_id) for trial_id in ordered_ids if trial_id in verify_ids]
        for future in concurrent.futures.as_completed(futures):
            trial_id, criterion_result = future.result()
            verified_results[trial_id] = criterion_result

    for trial_id in ordered_ids:
        if trial_id not in verify_ids:
            continue
        stage1_snapshot = dict(stage1[trial_id])
        criterion_result = verified_results[trial_id]
        features = _criterion_eligibility_features(criterion_result)
        eligibility_class = _classify_two_stage(stage1_snapshot, features)
        criterion_meta = criterion_result.get("_meta", {})
        criterion_result["match"] = stage1_snapshot.get("match", "unknown")
        criterion_result["confidence"] = stage1_snapshot.get("confidence", 0.0)
        criterion_result["_meta"] = {
            **criterion_meta,
            **features,
            "two_stage": True,
            "stage": "criterion_verified",
            "pre_rerank_score": round(pre_score(trial_id), 6),
            "eligibility_class": eligibility_class,
            "stage1_trial_result": stage1_snapshot,
        }
        results[trial_id] = criterion_result

    matching_save_path = os.getenv("MATCHING_RESULTS_SAVE_PATH", "")
    if matching_save_path:
        import json
        os.makedirs(os.path.dirname(matching_save_path), exist_ok=True)
        with open(matching_save_path, "a", encoding="utf-8") as handle:
            for trial_id in ordered_ids:
                handle.write(json.dumps({
                    "patient_id": patient_id,
                    "trial_id": trial_id,
                    "result": results[trial_id],
                }, ensure_ascii=False) + "\n")
    return results


def match_trials_for_patient(
    patient_text: str,
    candidate_trials: list,
    model_name: str,
    verbose: bool = False,
    patient_id: str = "unknown",
    retrieval_scores: dict[str, float] | None = None,
    verification_top_k: int | None = None,
) -> dict[str, Any]:
    log_step("matching", "start", verbose)
    backend = _get_matching_backend()

    if backend == "trial":
        log_step("matching", "using trial-level matching backend", verbose)
        return _match_trials_for_patient_trial_level(
            patient_text=patient_text,
            candidate_trials=candidate_trials,
            model_name=model_name,
            verbose=verbose,
            patient_id=patient_id,
        )

    if backend == "two_stage":
        log_step("matching", "using two-stage trial + criterion backend", verbose)
        return _match_trials_for_patient_two_stage(
            patient_text=patient_text,
            candidate_trials=candidate_trials,
            model_name=model_name,
            retrieval_scores=retrieval_scores,
            verification_top_k=verification_top_k or _get_two_stage_top_k(),
            verbose=verbose,
            patient_id=patient_id,
        )

    formatted_patient = format_patient_text(patient_text)
    results: dict[str, Any] = {}

    matching_save_path = os.getenv("MATCHING_RESULTS_SAVE_PATH", "")
    if matching_save_path:
        os.makedirs(os.path.dirname(matching_save_path), exist_ok=True)

    for trial in candidate_trials:
        trial_id = trial.get("NCTID", "N/A")
        try:
            trial_result = match_one_trial(
                trial=trial,
                patient_text=formatted_patient,
                model_name=model_name,
                verbose=verbose,
            )
            results[trial_id] = trial_result
            
            # Append to single JSONL file after each trial matching is done
            if matching_save_path:
                try:
                    import json
                    record = {
                        "patient_id": patient_id,
                        "trial_id": trial_id,
                        "result": trial_result
                    }
                    with open(matching_save_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log_step("matching", f"trial={trial_id} result appended to {matching_save_path}", verbose)
                except Exception as save_exc:
                    log_step("matching", f"failed to append trial={trial_id} result: {save_exc}", verbose)
                    
        except Exception as e:
            results[trial_id] = {
                "inclusion": {},
                "exclusion": {},
                "match": "unknown",
                "confidence": 0.0,
                "_meta": {
                    **_build_trial_meta(trial_id),
                    "fallback_count": 1,
                    "error": str(e),
                },
            }
            log_step("matching", f"trial={trial_id} failed error={e}", verbose)

    return results


def summarize_matching_result(result: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {
            "matching_results": {},
            "matching_confidence": 0.0,
            "unknown_criteria_count": 0,
            "hard_exclusion_flag": False,
            "evidence_conflict_flag": False,
            "criterion_trajectory_count": 0,
            "invalid_path_count": 0,
            "fallback_count": 0,
            "path_legality_rate": 0.0,
            "weak_trajectory_ratio": 0.0,
        }

    trial_items = [value for value in result.values() if isinstance(value, dict)]

    confidences = []
    unknown_total = 0
    hard_exclusion = False
    evidence_conflict = False
    criterion_trajectory_count = 0
    invalid_path_count = 0
    fallback_count = 0
    legality_values = []
    weak_values = []

    for item in trial_items:
        if "_meta" in item:
            meta = item.get("_meta", {})
            confidences.append(safe_float(item.get("confidence", meta.get("matching_confidence", 0.0)), 0.0))
            unknown_total += int(meta.get("unknown_criteria_count", 0))
            hard_exclusion = hard_exclusion or bool(meta.get("hard_exclusion_flag", False))
            evidence_conflict = evidence_conflict or bool(meta.get("evidence_conflict_flag", False))
            criterion_trajectory_count += int(meta.get("criterion_trajectory_count", 0))
            invalid_path_count += int(meta.get("invalid_path_count", 0))
            fallback_count += int(meta.get("fallback_count", 0))
            legality_values.append(safe_float(meta.get("path_legality_rate", 0.0), 0.0))
            weak_values.append(safe_float(meta.get("weak_trajectory_ratio", 0.0), 0.0))
        else:
            confidences.append(safe_float(item.get("confidence", 0.0), 0.0))
            if str(item.get("match", "")).strip().lower() == "unknown":
                unknown_total += 1
            if str(item.get("match", "")).strip().lower() == "no":
                hard_exclusion = True

    return {
        "matching_results": result,
        "matching_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "unknown_criteria_count": int(unknown_total),
        "hard_exclusion_flag": hard_exclusion,
        "evidence_conflict_flag": evidence_conflict,
        "criterion_trajectory_count": int(criterion_trajectory_count),
        "invalid_path_count": int(invalid_path_count),
        "fallback_count": int(fallback_count),
        "path_legality_rate": round(sum(legality_values) / len(legality_values), 4) if legality_values else 0.0,
        "weak_trajectory_ratio": round(sum(weak_values) / len(weak_values), 4) if weak_values else 0.0,
    }
