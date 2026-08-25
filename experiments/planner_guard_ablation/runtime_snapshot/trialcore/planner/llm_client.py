from __future__ import annotations

from typing import Any

from trialcore.utils.openai_compatible_client import (
    build_client as build_openai_client,
    extract_response_text,
    record_llm_usage,
)
import time

class PlannerLLMClient:
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        del base_url
        del api_key
        self.client = build_openai_client()

    def complete(self, prompt: str, timeout: float | None = None) -> str:
        request_args: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a precise workflow planner. Return only one valid action name."},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": 64,
        }
        if timeout is not None:
            request_args["timeout"] = timeout

        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**request_args)
        except Exception as exc:
            record_llm_usage(self.model_name, None, time.perf_counter() - started, False, error=str(exc))
            raise
        record_llm_usage(self.model_name, response, time.perf_counter() - started, True)
        return extract_response_text(response) or ""

    def chat(self, system_prompt: str, user_prompt: str, timeout: float | None = None) -> str:
        request_args: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        if timeout is not None:
            request_args["timeout"] = timeout

        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**request_args)
        except Exception as exc:
            record_llm_usage(self.model_name, None, time.perf_counter() - started, False, error=str(exc))
            raise
        record_llm_usage(self.model_name, response, time.perf_counter() - started, True)
        return extract_response_text(response) or ""

def call_llm(system_prompt: str, user_prompt: str, model_name: str, temperature: float = 0.0) -> str:
    client = PlannerLLMClient(model_name=model_name, temperature=temperature)
    return client.chat(system_prompt, user_prompt)


# Backward-compatible alias to avoid touching the rest of the codebase.
OpenAIPlannerClient = PlannerLLMClient
