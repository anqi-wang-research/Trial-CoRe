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
from .prompt_builder import build_path_generation_prompt

DEFAULT_PATH_TIMEOUT = float(os.getenv("TRIALCORE_PATH_TIMEOUT", "90"))


def _clean_model_output(output: str) -> str:
    if not output:
        return ""
    cleaned = output.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) > 2:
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
    # Try to find the outermost JSON structure (either { } or [ ])
    start_brace = output.find("{")
    start_bracket = output.find("[")
    
    start = -1
    if start_brace != -1 and (start_bracket == -1 or start_brace < start_bracket):
        start = start_brace
        end = output.rfind("}")
    elif start_bracket != -1:
        start = start_bracket
        end = output.rfind("]")
    
    if start != -1 and end != -1 and end > start:
        return output[start : end + 1]
    return output


def _safe_load_json(raw_output: str) -> dict[str, Any] | list[Any] | None:
    cleaned = _clean_model_output(raw_output)
    for candidate in (cleaned, _extract_json_substring(cleaned)):
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
            if isinstance(payload, (dict, list)):
                return payload
        except Exception:
            continue
    
    # If we are here, parsing failed. Log a snippet of the raw output for debugging.
    if raw_output:
        snippet = raw_output[:200].replace("\n", " ")
        log_step("matching-debug", f"Failed to parse JSON from model output snippet: {snippet}...", True)
    return None


def _call_with_timeout(timeout: float, **request_kwargs) -> str:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(chat_completion_text, timeout=timeout, **request_kwargs)
        return future.result(timeout=timeout)


def _extract_paths_with_fallback(model_name: str, system_prompt: str, user_prompt: str) -> list[list[str]]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # Strict JSON call first for providers that support it.
    try:
        log_step(
            "matching-debug",
            (
                f"Path generation LLM Input (JSON mode, provider={provider_label()}):\n"
                f"System: {system_prompt[:200]}...\nUser: {user_prompt[-500:]}"
            ),
            True,
        )
        response = _call_with_timeout(
            DEFAULT_PATH_TIMEOUT,
            model_name=model_name,
            messages=messages,
            temperature=0,
            max_tokens=512,
            json_mode=True,
        )
        text = response
        log_step("matching-debug", f"Path generation LLM Output (JSON mode): {text}", True)
        if not text:
            log_step("matching-debug", f"JSON-mode returned empty text for model {model_name}", True)
        
        payload = _safe_load_json(text)
        
        paths = []
        if isinstance(payload, dict):
            paths = payload.get("paths", [])
        elif isinstance(payload, list):
            paths = payload

        valid_paths = [path for path in paths if isinstance(path, list) and path]
        if valid_paths:
            return valid_paths
        else:
            log_step("matching-debug", f"No valid paths found in JSON payload. Raw text: {text[:100]}...", True)
    except Exception as e:
        log_step("matching-debug", f"Exception in JSON-mode path extraction: {e}", True)
        pass

    # Plain text call fallback to reduce provider compatibility issues.
    try:
        response = _call_with_timeout(
            DEFAULT_PATH_TIMEOUT,
            model_name=model_name,
            messages=messages,
            temperature=0,
            max_tokens=512,
        )
        text = response
        if not text:
            log_step("matching-debug", f"Plain-mode returned empty text for model {model_name}", True)

        payload = _safe_load_json(text)
        
        paths = []
        if isinstance(payload, dict):
            paths = payload.get("paths", [])
        elif isinstance(payload, list):
            paths = payload
            
        valid_paths = [path for path in paths if isinstance(path, list) and path]
        if valid_paths:
            return valid_paths
        else:
            log_step("matching-debug", f"No valid paths found in plain-mode payload. Raw text: {text[:100]}...", True)
            return []
    except Exception as e:
        log_step("matching-debug", f"Exception in plain-mode path extraction: {e}", True)
        return []


def generate_candidate_paths(
    patient_text: str,
    trial_text: str,
    criterion_text: str,
    criterion_type: str,
    action_kb_text: str,
    model_name: str,
    n_paths: int = 4,
) -> list[list[str]]:
    system_prompt, user_prompt = build_path_generation_prompt(
        patient_text=patient_text,
        trial_text=trial_text,
        criterion_text=criterion_text,
        criterion_type=criterion_type,
        action_kb_text=action_kb_text,
        n_paths=n_paths,
    )
    return _extract_paths_with_fallback(model_name, system_prompt, user_prompt)
