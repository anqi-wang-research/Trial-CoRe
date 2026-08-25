from __future__ import annotations

import concurrent.futures
import json
import os
from typing import Any

from trialcore.utils.logging_utils import log_step
from trialcore.utils.openai_compatible_client import (
    chat_completion_text,
    provider_label,
)
from .prompt_builder import build_group_trajectory_prompt, build_trajectory_prompt

DEFAULT_TRAJECTORY_TIMEOUT = float(os.getenv("TRIALCORE_TRAJECTORY_TIMEOUT", "300"))


def _clean_model_output(output: str) -> str:
    if not output:
        return ""
    cleaned = output.strip()
    # Remove markdown code fences if present
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) > 2:
            # Check if first line is ```json or just ```
            if lines[0].strip().lower().startswith("```json"):
                cleaned = "\n".join(lines[1:-1])
            else:
                cleaned = "\n".join(lines[1:-1])
    
    cleaned = cleaned.strip("`").strip()
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    return cleaned


def _extract_json_substring(output: str) -> str:
    if not output:
        return ""

    # 1. Prefer fenced code blocks.
    import re
    code_blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", output, re.DOTALL | re.IGNORECASE)
    if code_blocks:
        return code_blocks[-1]

    # 2. Search backward for a balanced { } block.
    last_brace_index = output.rfind("}")
    if last_brace_index == -1:
        return output

    stack = 0
    for i in range(last_brace_index, -1, -1):
        char = output[i]
        if char == "}":
            stack += 1
        elif char == "{":
            stack -= 1
            if stack == 0:
                candidate = output[i : last_brace_index + 1]
                # Basic validation.
                if '"results"' in candidate or '"label"' in candidate or '"explanation"' in candidate:
                    return candidate
    
    # 3. Fall back to a regular expression.
    all_blocks = re.findall(r"\{.*?\}", output, re.DOTALL)
    if all_blocks:
        return all_blocks[-1]
    return output


def _safe_load_json(raw_output: str) -> dict[str, Any] | None:
    cleaned = _clean_model_output(raw_output)
    
    for candidate in (cleaned, _extract_json_substring(cleaned)):
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict):
                return payload
        except Exception:
            # Try to repair truncated JSON.
            try:
                fixed = candidate.strip()
                open_braces = fixed.count("{")
                close_braces = fixed.count("}")
                if open_braces > close_braces:
                    fixed += "}" * (open_braces - close_braces)
                payload = json.loads(fixed)
                if isinstance(payload, dict):
                    return payload
            except:
                continue
    return None


def _canonicalize_label(raw_label: Any, criterion_type: str) -> str:
    label = str(raw_label or "").strip().lower()
    if criterion_type == "inclusion":
        mapping = {
            "yes": "included",
            "no": "not included",
            "met": "included",
            "not met": "not included",
            "eligible": "included",
            "ineligible": "not included",
        }
        return mapping.get(label, label)
    mapping = {
        "yes": "excluded",
        "no": "not excluded",
        "met": "excluded",
        "not met": "not excluded",
        "eligible": "not excluded",
        "ineligible": "excluded",
    }
    return mapping.get(label, label)


def _to_group_result_item(criterion_id: str, value: Any, criterion_type: str) -> dict[str, Any]:
    """
    Compatibility parser for group outputs from different prompt contracts, including:
    - {"criterion_id": "...", "explanation": "...", "evidence_sentence_ids": [...], "label": "...", ...}
    - [explanation, [evidence_ids], label]  (baseline3 style)
    - {"reasoning": "...", "sentence_ids": [...], "eligibility_label": "..."}
    """
    if isinstance(value, dict):
        explanation = (
            value.get("explanation")
            or value.get("reasoning")
            or value.get("analysis")
            or value.get("rationale")
            or ""
        )
        evidence_ids = (
            value.get("evidence_sentence_ids")
            or value.get("sentence_ids")
            or value.get("evidence_ids")
            or []
        )
        label = (
            value.get("label")
            or value.get("eligibility_label")
            or value.get("decision")
            or "not enough information"
        )
        confidence = value.get("confidence", 0.0)
    elif isinstance(value, list):
        # baseline3: [reason, [ids], label]
        explanation = value[0] if len(value) > 0 else ""
        evidence_ids = value[1] if len(value) > 1 else []
        label = value[2] if len(value) > 2 else "not enough information"
        confidence = 0.0
    else:
        explanation = str(value) if value is not None else ""
        evidence_ids = []
        label = "not enough information"
        confidence = 0.0

    if not isinstance(evidence_ids, list):
        evidence_ids = []

    parsed_ids = []
    for x in evidence_ids:
        try:
            parsed_ids.append(int(x))
        except Exception:
            continue

    return {
        "criterion_id": str(criterion_id),
        "explanation": str(explanation or ""),
        "evidence_sentence_ids": parsed_ids,
        "sufficiency": "sufficient" if parsed_ids else "insufficient",
        "label": _canonicalize_label(label, criterion_type),
        "confidence": float(confidence) if isinstance(confidence, (int, float)) else 0.0,
    }


def _normalize_group_results(payload: dict[str, Any], criterion_type: str) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []

    # New contract: {"results": [...]}
    if isinstance(payload.get("results"), list):
        out = []
        for item in payload["results"]:
            if not isinstance(item, dict):
                continue
            cid = item.get("criterion_id")
            if cid is None:
                continue
            out.append(_to_group_result_item(str(cid), item, criterion_type))
        if out:
            return out

    # Single item contract (model returned a single result instead of a list/results wrapper)
    if "criterion_id" in payload and "label" in payload:
        return [_to_group_result_item(str(payload["criterion_id"]), payload, criterion_type)]

    # Optional wrapped contract: {"inclusion": {...}} / {"exclusion": {...}}
    wrapped = payload.get(criterion_type)
    if isinstance(wrapped, dict):
        out = [_to_group_result_item(str(cid), val, criterion_type) for cid, val in wrapped.items()]
        if out:
            return out

    # baseline3-compatible dict: {"0": [reason, [ids], label], ...}
    # also supports dict-style values.
    out = []
    for cid, val in payload.items():
        # Skip obvious non-result metadata keys.
        if str(cid).lower() in {"results", "meta", "error", "message"}:
            continue
        out.append(_to_group_result_item(str(cid), val, criterion_type))
    return out


def _default_steps(selected_path: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "action": action,
            "thought_summary": "",
            "observation": "",
            "evidence_sentence_ids": [],
        }
        for action in selected_path
    ]


def _call_with_timeout(timeout: float, **request_kwargs) -> str:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(chat_completion_text, timeout=timeout, **request_kwargs)
        return future.result(timeout=timeout)


def _run_json_call(model_name: str, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
    """
    Try strict JSON mode first, then a plain-text mode fallback.
    Some local models occasionally return empty/invalid content under format='json'.
    """
    runtime_error = ""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        log_step(
            "matching-debug",
            (
                f"Trajectory LLM Input (JSON mode, provider={provider_label()}):\n"
                f"System: {system_prompt[:200]}...\nUser: {user_prompt[-800:]}"
            ),
            True,
        )
        response = _call_with_timeout(
            DEFAULT_TRAJECTORY_TIMEOUT,
            model_name=model_name,
            messages=messages,
            temperature=0,
            max_tokens=4096,
            json_mode=True,
        )
        text = response
        log_step("matching-debug", f"Trajectory LLM Output (JSON mode): {text}", True)
        payload = _safe_load_json(text) or {}
        if payload:
            return payload, runtime_error
    except Exception as e:
        runtime_error = str(e)
        log_step("matching-debug", f"Trajectory LLM JSON-mode Error: {e}", True)

    # Fallback call without format='json' to reduce empty-output failures.
    try:
        log_step("matching-debug", f"Trajectory LLM Input (Plain mode):\nUser: {user_prompt[-500:]}", True)
        response = _call_with_timeout(
            DEFAULT_TRAJECTORY_TIMEOUT,
            model_name=model_name,
            messages=messages,
            temperature=0,
            max_tokens=2048,
        )
        text = response
        log_step("matching-debug", f"Trajectory LLM Output (Plain mode): {text}", True)
        payload = _safe_load_json(text) or {}
        return payload, runtime_error
    except Exception as e:
        log_step("matching-debug", f"Trajectory LLM Plain-mode Error: {e}", True)
        if runtime_error:
            runtime_error = f"{runtime_error} | fallback_call_error={e}"
        else:
            runtime_error = str(e)
        return {}, runtime_error


def run_trajectory(
    patient_text: str,
    trial_text: str,
    criterion_text: str,
    criterion_type: str,
    required_actions: list[str],
    selected_path: list[str],
    action_kb_text: str,
    model_name: str,
) -> dict[str, Any]:
    del required_actions
    system_prompt, user_prompt = build_trajectory_prompt(
        patient_text=patient_text,
        trial_text=trial_text,
        criterion_text=criterion_text,
        criterion_type=criterion_type,
        action_kb_text=action_kb_text,
        selected_path=selected_path,
    )
    default_label = "not enough information"
    payload, runtime_error = _run_json_call(model_name, system_prompt, user_prompt)

    steps = payload.get("steps", [])
    if not isinstance(steps, list) or not steps:
        steps = _default_steps(selected_path)

    final_output = payload.get("final_output", {})
    # Compatibility: sometimes the model nests final_output inside the last step
    if not final_output and isinstance(steps, list) and len(steps) > 0:
        last_step = steps[-1]
        if isinstance(last_step, dict) and "final_output" in last_step:
            final_output = last_step["final_output"]
    
    if not isinstance(final_output, dict):
        final_output = {}
    
    # Normalize sufficiency boolean to string
    if "sufficiency" in final_output:
        val = final_output["sufficiency"]
        if isinstance(val, bool):
            final_output["sufficiency"] = "sufficient" if val else "insufficient"
    final_output.setdefault("explanation", "")
    final_output.setdefault("evidence_sentence_ids", [])
    final_output.setdefault("sufficiency", "insufficient")
    final_output.setdefault("label", default_label)
    final_output.setdefault("confidence", 0.0)

    return {"steps": steps, "final_output": final_output, "runtime_error": runtime_error}


def run_group_trajectory(
    patient_text: str,
    trial_text: str,
    criteria: list[dict[str, str]],
    criterion_type: str,
    model_name: str,
) -> dict[str, Any]:
    system_prompt, user_prompt = build_group_trajectory_prompt(
        patient_text=patient_text,
        trial_text=trial_text,
        criteria=criteria,
        criterion_type=criterion_type,
    )
    payload, runtime_error = _run_json_call(model_name, system_prompt, user_prompt)
    results = _normalize_group_results(payload, criterion_type)
    return {"results": results, "runtime_error": runtime_error}
