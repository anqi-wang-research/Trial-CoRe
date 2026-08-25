from __future__ import annotations

from typing import Any
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from openai import OpenAI

from .config_utils import get_llm_provider, require_openai_compatible_config


def build_client() -> OpenAI:
    base_url, api_key = require_openai_compatible_config()
    return OpenAI(base_url=base_url, api_key=api_key)


def provider_label() -> str:
    return get_llm_provider()


def flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                texts.append(str(part["text"]))
            elif isinstance(part, str):
                texts.append(part)
        return "\n".join(texts)
    return str(content) if content is not None else ""


def extract_response_text(response: Any) -> str:
    if not response or not hasattr(response, "choices") or not response.choices:
        return ""

    message = response.choices[0].message

    content = flatten_message_content(getattr(message, "content", None))
    if content.strip():
        return content

    reasoning_content = flatten_message_content(getattr(message, "reasoning_content", None))
    if reasoning_content.strip():
        return reasoning_content

    reasoning = flatten_message_content(getattr(message, "reasoning", None))
    if reasoning.strip():
        return reasoning

    try:
        if hasattr(message, "model_extra") and message.model_extra:
            for key in ("reasoning_content", "reasoning", "text", "content"):
                val = message.model_extra.get(key)
                text = flatten_message_content(val)
                if text.strip():
                    return text
    except Exception:
        pass

    return ""


def record_llm_usage(model_name: str, response: Any, latency_sec: float, success: bool, retry_count: int = 0, error: str | None = None) -> None:
    """Append a portable usage record when TRIALCORE_COST_LOG is configured."""
    output = os.getenv("TRIALCORE_COST_LOG")
    if not output:
        return
    usage = getattr(response, "usage", None) if response is not None else None
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "latency_sec": float(latency_sec),
        "success": bool(success),
        "retry_count": int(retry_count),
        "error": error,
        "measurement_type": "measured",
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def chat_completion_text(
    model_name: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: int | None = None,
    timeout: float | None = None,
    json_mode: bool = False,
    extra_request_args: dict[str, Any] | None = None,
    n_retry: int = 5,
) -> str:
    client = build_client()

    request_args: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        request_args["max_tokens"] = max_tokens
    if timeout is not None:
        request_args["timeout"] = timeout
    if json_mode:
        request_args["response_format"] = {"type": "json_object"}
    if extra_request_args:
        request_args.update(extra_request_args)

    import random
    
    last_exc = None
    for i in range(n_retry):
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(**request_args)
            record_llm_usage(model_name, response, time.perf_counter() - started, True, i)
            return extract_response_text(response)
        except Exception as e:
            record_llm_usage(model_name, None, time.perf_counter() - started, False, i, str(e))
            last_exc = e
            msg = str(e).lower()
            # Handle HTTP 429 Too Many Requests.
            if "429" in msg or "too many requests" in msg:
                # Exponential backoff plus random jitter.
                sleep_time = (2 ** (i + 1)) + random.random() * 2
                print(f"API Rate Limit (429) hit. Retrying {i+1}/{n_retry} in {sleep_time:.2f}s...", flush=True)
                time.sleep(sleep_time)
                continue
            # Briefly retry other errors such as 500/502/503/504.
            if any(code in msg for code in ["500", "502", "503", "504"]):
                sleep_time = 2 + random.random()
                print(f"API Server Error ({msg[:20]}). Retrying {i+1}/{n_retry} in {sleep_time:.2f}s...", flush=True)
                time.sleep(sleep_time)
                continue
            # Re-raise fatal errors immediately.
            raise e
            
    raise last_exc


def list_models_best_effort() -> list[str]:
    try:
        client = build_client()
        resp = client.models.list()
        names = []
        for item in getattr(resp, "data", []) or []:
            model_id = getattr(item, "id", None)
            if model_id:
                names.append(str(model_id))
        return names
    except Exception:
        return []
