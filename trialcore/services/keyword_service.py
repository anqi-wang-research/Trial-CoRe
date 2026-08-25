from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from trialcore.utils.config_utils import get_openai_base_url
from trialcore.utils.logging_utils import log_step
from trialcore.utils.openai_compatible_client import (
    build_client as build_openai_client,
    extract_response_text as extract_chat_response_text,
)
from trialcore.utils.result_utils import infer_keyword_quality

DEFAULT_KEYWORD_TIMEOUT = float(os.getenv("TRIALCORE_KEYWORD_TIMEOUT", "300"))
DEFAULT_KEYWORD_RETRY_COUNT = max(0, int(os.getenv("TRIALCORE_KEYWORD_RETRY_COUNT", "1")))
DEFAULT_KEYWORD_RETRY_DELAY = max(0.0, float(os.getenv("TRIALCORE_KEYWORD_RETRY_DELAY", "1.5")))


def _resolve_base_url() -> str:
    return get_openai_base_url()


def _build_client():
    """
    Build the client lazily so environment-variable changes remain effective.
    """
    return build_openai_client()


def _is_timeout_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "timed out" in msg
        or "timeout" in msg
        or "read timeout" in msg
        or "request timed out" in msg
    )


def _flatten_message_content(content: Any) -> str:
    """
    Handle potential list of content parts in some OpenAI-compatible models.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                texts.append(part["text"])
            elif isinstance(part, str):
                texts.append(part)
        return "\n".join(texts)
    return str(content) if content is not None else ""


def _extract_response_text(response: Any, verbose: bool = False) -> str:
    text = extract_chat_response_text(response)
    if text.strip():
        return text
    if verbose:
        log_step("keyword", "response text extraction returned empty content", verbose)
    return ""


def get_keyword_generation_messages(note: str, verbose: bool = False):
    log_step("keyword", "building prompt messages", verbose)
    system = (
        "You are a professional medical assistant helping to search for clinical trials. "
        "Summarize the patient's condition and provide search keywords. "
        "At the end of your response, you MUST provide the result in EXACTLY the following JSON format:\n"
        '{"summary": "A concise summary of the patient", "conditions": ["keyword1", "keyword2", ...]}\n'
        "Important: \n"
        "1. Do not use placeholders like 'Str(summary)' in the final JSON.\n"
        "2. Ensure the JSON is a single valid block.\n"
        "3. If you include thinking or reasoning, do it before the JSON block."
    )
    prompt = f"Patient Description:\n{note}\n\nPlease provide the JSON output now:"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def clean_model_output(output: str, verbose: bool = False) -> str:
    """
    Preserve the original JSON structure and avoid excessive cleanup.
    """
    log_step("keyword", "cleaning model output", verbose)
    if not output:
        return ""

    cleaned = output.strip()

    # Remove a surrounding ```json ... ``` fence.
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    # Remove a leading json prefix.
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()

    return cleaned


def extract_json_substring(output: str, verbose: bool = False) -> str:
    """
    Extract the outermost JSON object from model output when possible.

    Strategy:
    1. Prefer a fenced ```json ... ``` block.
    2. Otherwise search backward for a balanced { } block.
    """
    log_step("keyword", "extracting json substring", verbose)
    if not output:
        return ""

    # 1. Prefer fenced code blocks.
    code_blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", output, re.DOTALL | re.IGNORECASE)
    if code_blocks:
        return code_blocks[-1]

    # 2. Search backward for a balanced { } block.
    # Start from the final } and locate its matching {.
    
    last_brace_index = output.rfind("}")
    if last_brace_index == -1:
        return output

    # Backward brace-matching algorithm.
    stack = 0
    for i in range(last_brace_index, -1, -1):
        char = output[i]
        if char == "}":
            stack += 1
        elif char == "{":
            stack -= 1
            if stack == 0:
                # Found the matching opening brace.
                candidate = output[i : last_brace_index + 1]
                # Basic validation: check for expected keys.
                if '"summary"' in candidate or '"conditions"' in candidate:
                    # Reject placeholder values.
                    if "Str(" not in candidate and "List[" not in candidate:
                        return candidate
                    else:
                        # Continue searching backward.
                        continue
    
    # 3. If brace matching fails, use a non-greedy regular expression and
    # prefer blocks containing the expected keys.
    all_blocks = re.findall(r"\{.*?\}", output, re.DOTALL)
    if all_blocks:
        for block in reversed(all_blocks):
            if ('"summary"' in block or '"conditions"' in block) and ("Str(" not in block):
                return block
        return all_blocks[-1]

    return output


def fix_incomplete_json(output: str, verbose: bool = False) -> str:
    log_step("keyword", "trying to fix incomplete json", verbose)
    if not output:
        return "{}"

    fixed = output.strip()
    
    # 1. Repair a truncated quoted string with a simple quote-count heuristic.
    if fixed.count('"') % 2 != 0:
        fixed += '"'
        
    # 2. Append missing closing braces and brackets.
    open_braces = fixed.count("{")
    close_braces = fixed.count("}")
    if open_braces > close_braces:
        fixed += "}" * (open_braces - close_braces)
        
    open_brackets = fixed.count("[")
    close_brackets = fixed.count("]")
    if open_brackets > close_brackets:
        fixed += "]" * (open_brackets - close_brackets)

    if not fixed.startswith("{"):
        fixed = "{" + fixed
    if not fixed.endswith("}"):
        fixed = fixed + "}"
        
    return fixed


def safe_parse_json(output: Any, verbose: bool = False):
    log_step("keyword", "parsing json", verbose)

    try:
        if isinstance(output, dict):
            log_step("keyword", "output is already dict", verbose)
            return output

        if output is None:
            raise ValueError("output is None")

        raw_str = str(output)
        
        # 1. Try parsing directly.
        cleaned_output = clean_model_output(raw_str, verbose=verbose)
        try:
            parsed = json.loads(cleaned_output)
            log_step("keyword", "json parsed successfully", verbose)
            return parsed
        except json.JSONDecodeError:
            pass

        # 2. Extract a candidate substring and parse it.
        extracted = extract_json_substring(raw_str, verbose=verbose)
        try:
            parsed = json.loads(extracted)
            log_step("keyword", "json extracted and parsed successfully", verbose)
            return parsed
        except json.JSONDecodeError as e:
            log_step("keyword", f"json extract parse failed: {e}", verbose)
            
            # 3. Apply more aggressive cleanup and repair.
            # Remove possible trailing commas.
            repaired = re.sub(r",\s*([\]}])", r"\1", extracted)
            # Replace single quotes with double quotes only after parsing fails.
            repaired = re.sub(r"\'", '"', repaired)
            
            try:
                parsed = json.loads(repaired)
                log_step("keyword", "json repaired (commas/quotes) and parsed successfully", verbose)
                return parsed
            except:
                pass

        # 4. Finally try fix_incomplete_json.
        try:
            fixed_output = fix_incomplete_json(extracted, verbose=verbose)
            parsed = json.loads(fixed_output)
            log_step("keyword", "json repaired (incomplete) successfully", verbose)
            return parsed
        except Exception as e3:
            log_step("keyword", f"all json parsing strategies failed. error: {e3}", verbose)
            return {
                "summary": "JSON parsing failed",
                "conditions": [],
                "raw_response": raw_str[:1000] if raw_str else "Empty response",
            }

    except Exception as e:
        log_step("keyword", f"unexpected parsing error: {e}", verbose)
        return {
            "summary": "Parsing error",
            "conditions": [],
            "error": str(e),
        }


def generate_keywords_for_patient(patient_text: str, model_name: str, verbose: bool = False) -> dict:
    log_step("keyword", f"start for model={model_name}", verbose)

    if model_name.lower() == "none":
        log_step("keyword", "ablation mode: using raw text as keyword", verbose)
        return {
            "summary": patient_text[:100] + "...",
            "conditions": [patient_text],
            "raw_output": "ablation",
            "quality": 1.0
        }

    if not patient_text or not str(patient_text).strip():
        log_step("keyword", "empty patient_text", verbose)
        return {
            "summary": "Empty patient text",
            "conditions": [],
            "error": "patient_text is empty",
            "raw_output": "",
        }

    messages = get_keyword_generation_messages(patient_text, verbose=verbose)
    base_url = _resolve_base_url()

    log_step(
        "keyword",
        f"calling model={model_name} base_url={base_url} timeout={DEFAULT_KEYWORD_TIMEOUT}s",
        verbose,
    )

    client = _build_client()

    try:
        total_attempts = 1 + DEFAULT_KEYWORD_RETRY_COUNT
        response = None
        last_exc: Exception | None = None
        original_output = ""

        for attempt in range(1, total_attempts + 1):
            try:
                t0 = time.time()
                log_step(
                    "keyword",
                    f"model call attempt={attempt}/{total_attempts} timeout={DEFAULT_KEYWORD_TIMEOUT}s",
                    verbose,
                )
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0,
                    max_tokens=2048,
                    timeout=DEFAULT_KEYWORD_TIMEOUT,
                )
                elapsed = time.time() - t0
                log_step("keyword", f"model call finished elapsed={elapsed:.2f}s attempt={attempt}", verbose)

                # Robust extraction
                original_output = _extract_response_text(response, verbose=verbose)

                if not original_output.strip():
                    # Diagnostic print
                    try:
                        msg = response.choices[0].message
                        diag = {
                            "has_content": hasattr(msg, "content") and bool(msg.content),
                            "has_reasoning": hasattr(msg, "reasoning_content") and bool(msg.reasoning_content),
                            "finish_reason": response.choices[0].finish_reason,
                        }
                        log_step("keyword", f"empty response diagnostic: {diag}", verbose)
                    except:
                        pass

                    if attempt < total_attempts:
                        log_step("keyword", f"empty response, retrying... ({attempt}/{total_attempts})", verbose)
                        if DEFAULT_KEYWORD_RETRY_DELAY > 0:
                            time.sleep(DEFAULT_KEYWORD_RETRY_DELAY)
                        continue
                    else:
                        log_step("keyword", "empty response, no more retries", verbose)
                
                break

            except Exception as e:
                last_exc = e
                elapsed = time.time() - t0
                timeout_like = _is_timeout_error(e)
                log_step(
                    "keyword",
                    f"model call failed attempt={attempt} elapsed={elapsed:.2f}s timeout_like={timeout_like}: {e}",
                    verbose,
                )
                if attempt < total_attempts:
                    if DEFAULT_KEYWORD_RETRY_DELAY > 0:
                        time.sleep(DEFAULT_KEYWORD_RETRY_DELAY)
                    continue
                raise

        if response is None:
            raise RuntimeError(f"keyword model call returned no response. last_error={last_exc}")

    except Exception as e:
        log_step("keyword", f"model call failed: {e}", verbose)
        return {
            "summary": "Keyword generation failed",
            "conditions": [],
            "error": str(e),
            "raw_output": "",
        }

    log_step("keyword", f"raw output length={len(original_output)}", verbose)
    if original_output:
        log_step("keyword", f"raw output preview={original_output[:200]}", verbose)

    processed_output = clean_model_output(original_output, verbose=verbose)
    parsed_output = safe_parse_json(processed_output, verbose=verbose)

    if not isinstance(parsed_output, dict):
        parsed_output = {
            "summary": "Invalid response format",
            "conditions": [],
            "raw": str(parsed_output)[:500],
        }

    if "summary" not in parsed_output:
        parsed_output["summary"] = "No summary provided"

    if "conditions" not in parsed_output or not isinstance(parsed_output.get("conditions"), list):
        parsed_output["conditions"] = []

    # Clean condition content.
    parsed_output["conditions"] = [
        str(x).strip()
        for x in parsed_output["conditions"]
        if str(x).strip()
    ]

    parsed_output["raw_output"] = original_output
    return parsed_output


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def detect_missing_critical_fields(patient_text: str, conditions: list[str], summary: str = "") -> dict[str, list[str]]:
    patient_text_norm = _normalize_text(patient_text)
    summary_norm = _normalize_text(summary)
    condition_text = _normalize_text(" ".join(str(c) for c in conditions if str(c).strip()))
    combined = " ".join(x for x in [patient_text_norm, summary_norm, condition_text] if x)

    hard_missing = []
    soft_missing = []

    diagnosis_hints = [
        "cancer", "carcinoma", "tumor", "tumour", "lymphoma", "leukemia", "leukaemia",
        "diagnosis", "astrocytoma", "glioma", "glioblastoma", "neoplasm", "malign",
        "sarcoma", "melanoma", "myeloma", "adenocarcinoma", "blastoma", "metast",
        "spinal cord", "brain tumor",
    ]
    age_hints = ["year-old", "years old", " age ", " yo "]
    sex_hints = ["male", "female", "man", "woman"]

    if not any(h in combined for h in diagnosis_hints):
        soft_missing.append("diagnosis")
    if not any(h in patient_text_norm for h in age_hints):
        soft_missing.append("age")
    if not any(h in patient_text_norm for h in sex_hints):
        soft_missing.append("sex")
    if not conditions:
        hard_missing.append("search_conditions")

    hard_missing = sorted(set(hard_missing))
    soft_missing = sorted(set(soft_missing))
    return {
        "hard_missing_fields": hard_missing,
        "soft_missing_fields": soft_missing,
        "critical_fields_missing": sorted(set(hard_missing + soft_missing)),
    }


def summarize_keyword_result(result: dict, patient_text: str) -> dict[str, Any]:
    conditions = [str(x).strip() for x in result.get("conditions", []) if str(x).strip()]
    summary = result.get("summary", "")
    missing_fields = detect_missing_critical_fields(patient_text, conditions, summary)
    
    out = {
        "keyword_summary": summary,
        "keyword_conditions": conditions,
        "keyword_raw_output": result,
        "keyword_quality": infer_keyword_quality(conditions),
        "query_ready": bool(conditions),
        **missing_fields,
    }
    
    # Propagate error if present
    if "error" in result:
        out["errors"] = [f"Keyword service error: {result['error']}"]
        
    return out
