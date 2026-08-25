from __future__ import annotations

import concurrent.futures
import difflib
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from .action_defs import ActionDefinition, get_allowed_next_actions, load_action_kb
from .action_enums import ActionName
from .guards import GuardDecision, apply_guard_rules
from .prompt_builder import build_planner_prompt

logger = logging.getLogger(__name__)
DEFAULT_LLM_TIMEOUT = 10.0  # seconds
DEFAULT_LLM_RETRY_BACKOFF = 1.5
VALID_PLANNER_POLICIES = {"rule", "hybrid", "llm"}


@dataclass
class RoutingDecision:
    current_action: str
    candidate_actions: list[str]
    valid_actions: list[str]
    selected_action: str
    blocked_reasons: dict[str, str]
    guard_rule_ids: dict[str, str] | None = None
    source: str = "rule"


class PlannerRouter:
    def __init__(
        self,
        action_kb: dict[str, ActionDefinition] | None = None,
        use_llm: bool = False,
        llm_client: Any | None = None,
        max_retry: int = 2,
        policy: str = "rule",
        llm_timeout: float = DEFAULT_LLM_TIMEOUT,
        planner_enabled: bool = True,
        guard_rules_enabled: bool = True,
    ) -> None:
        policy = (policy or "rule").strip().lower()
        if policy not in VALID_PLANNER_POLICIES:
            raise ValueError(f"Unsupported planner policy: {policy}")
        self.action_kb = action_kb or load_action_kb()
        self.policy = policy
        self.use_llm = use_llm or policy in {"hybrid", "llm"}
        self.llm_client = llm_client
        self.max_retry = max_retry
        self.llm_timeout = llm_timeout
        self.planner_enabled = bool(planner_enabled)
        self.guard_rules_enabled = bool(guard_rules_enabled)

    def get_candidate_actions(self, current_action: str) -> list[str]:
        return get_allowed_next_actions(self.action_kb, current_action)

    def get_valid_actions(self, state: dict) -> GuardDecision:
        candidates = self.get_candidate_actions(state.get("current_action", ActionName.KEYWORD.value))
        if not self.guard_rules_enabled:
            return GuardDecision(valid_actions=candidates)
        return apply_guard_rules(
            state,
            candidates,
            max_retry=self.max_retry,
        )

    def _fixed_route_action(self, current_action: str) -> str:
        fixed_next = {
            ActionName.KEYWORD.value: ActionName.RETRIEVAL.value,
            ActionName.RETRIEVAL.value: ActionName.MATCHING.value,
            ActionName.MATCHING.value: ActionName.AGGREGATION.value,
            ActionName.AGGREGATION.value: ActionName.RANKING.value,
            ActionName.RANKING.value: ActionName.REPORT.value,
            ActionName.REPORT.value: ActionName.STOP.value,
        }
        return fixed_next.get(current_action, ActionName.STOP.value)

    def select_next_action(self, state: dict) -> RoutingDecision:
        current_action = state.get("current_action", ActionName.KEYWORD.value)
        candidate_actions = self.get_candidate_actions(current_action)
        guard_decision = self.get_valid_actions(state)

        selected_action: str
        source: str
        valid_actions = guard_decision.valid_actions
        blocked_reasons = guard_decision.reasons

        if not self.planner_enabled:
            proposed = self._fixed_route_action(current_action)
            if proposed in valid_actions:
                selected_action = proposed
                source = "fixed_route"
            elif ActionName.REPORT.value in valid_actions:
                selected_action = ActionName.REPORT.value
                source = "fixed_route_guard_redirect"
            elif ActionName.STOP.value in valid_actions:
                selected_action = ActionName.STOP.value
                source = "fixed_route_guard_stop"
            else:
                selected_action = valid_actions[0] if valid_actions else ActionName.STOP.value
                source = "fixed_route_fallback"
            return RoutingDecision(
                current_action,
                candidate_actions,
                valid_actions,
                selected_action,
                blocked_reasons,
                guard_rule_ids=guard_decision.rule_ids,
                source=source,
            )

        if self.policy == "llm":
            llm_space = guard_decision.valid_actions or [ActionName.STOP.value]
            selected = self._select_next_action_with_llm(state, llm_space)
            if selected in llm_space:
                selected_action = selected
                source = "llm"
            else:
                selected_action = self._select_next_action_rule_only(state, llm_space)
                source = "llm_fallback"
            valid_actions = llm_space
            blocked_reasons = guard_decision.reasons
        elif self.policy == "hybrid":
            if self.use_llm and self.llm_client is not None and guard_decision.valid_actions:
                selected = self._select_next_action_with_llm(state, guard_decision.valid_actions)
                if selected in guard_decision.valid_actions:
                    selected_action = selected
                    source = "llm"
                else:
                    selected_action = self._select_next_action_rule_only(state, guard_decision.valid_actions)
                    source = "rule_fallback"
            else:
                selected_action = self._select_next_action_rule_only(state, guard_decision.valid_actions)
                source = "rule"
        else:
            selected_action = self._select_next_action_rule_only(state, guard_decision.valid_actions)
            source = "rule"

        return RoutingDecision(
            current_action,
            candidate_actions,
            valid_actions,
            selected_action,
            blocked_reasons,
            guard_rule_ids=guard_decision.rule_ids,
            source=source,
        )

    def _select_next_action_rule_only(self, state: dict, valid_actions: list[str]) -> str:
        if not valid_actions:
            return ActionName.STOP.value
        cur = state.get("current_action", ActionName.KEYWORD.value)
        if state.get("human_review_required") and ActionName.HUMAN_REVIEW.value in valid_actions:
            return ActionName.HUMAN_REVIEW.value
        hard_missing = bool(state.get("hard_missing_fields"))
        missing_info_emitted = bool(state.get("missing_info_request_emitted"))

        if cur == ActionName.KEYWORD.value:
            if state.get("query_ready", False) and ActionName.RETRIEVAL.value in valid_actions:
                return ActionName.RETRIEVAL.value
            if hard_missing and not missing_info_emitted and ActionName.ASK_MISSING_INFO.value in valid_actions:
                return ActionName.ASK_MISSING_INFO.value
        if hard_missing and not missing_info_emitted and ActionName.ASK_MISSING_INFO.value in valid_actions:
            return ActionName.ASK_MISSING_INFO.value
        if cur == ActionName.RETRIEVAL.value:
            if state.get("retrieved_trial_count", 0) > 0 and ActionName.MATCHING.value in valid_actions:
                return ActionName.MATCHING.value
            if ActionName.KEYWORD.value in valid_actions:
                return ActionName.KEYWORD.value
        if cur == ActionName.MATCHING.value:
            if ActionName.AGGREGATION.value in valid_actions:
                return ActionName.AGGREGATION.value
            if (state.get("hard_exclusion_flag") or state.get("evidence_conflict_flag")) and ActionName.HUMAN_REVIEW.value in valid_actions:
                return ActionName.HUMAN_REVIEW.value
        if cur == ActionName.AGGREGATION.value:
            if ActionName.RANKING.value in valid_actions:
                return ActionName.RANKING.value
        if cur == ActionName.RANKING.value:
            if ActionName.REPORT.value in valid_actions:
                return ActionName.REPORT.value
        if cur == ActionName.REPORT.value and ActionName.STOP.value in valid_actions:
            return ActionName.STOP.value
        return valid_actions[0]

    def _call_llm_with_timeout(self, prompt: str, timeout: float) -> str:
        try:
            return self.llm_client.complete(prompt, timeout=timeout)
        except TypeError:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(self.llm_client.complete, prompt)
                return future.result(timeout=timeout)

    def _normalize_llm_text(self, raw: Any) -> str:
        text = str(raw).strip()
        text = re.sub(r"\s+", " ", text)
        text = text.strip(" .\n\t")
        return text.lower()

    def _select_next_action_with_llm(self, state: dict, valid_actions: list[str]) -> str | None:
        prompt = build_planner_prompt(state, valid_actions, self.action_kb)
        timeout = self.llm_timeout
        backoff = DEFAULT_LLM_RETRY_BACKOFF

        last_exc: Exception | None = None
        for attempt in range(1, max(1, self.max_retry) + 1):
            try:
                raw_response = self._call_llm_with_timeout(prompt, timeout=timeout)
                text = self._normalize_llm_text(raw_response)

                for action in valid_actions:
                    if action.lower() == text:
                        return action

                for action in valid_actions:
                    if action.lower() in text:
                        return action

                m = re.search(r"(?:action[:\-]\s*|next action is\s+|choose\s+)([A-Za-z_]+)", text, re.IGNORECASE)
                if m:
                    candidate = m.group(1).strip().upper()
                    for action in valid_actions:
                        if candidate == action.upper():
                            return action

                matches = difflib.get_close_matches(text, [a.lower() for a in valid_actions], n=1, cutoff=0.6)
                if matches:
                    for action in valid_actions:
                        if action.lower() == matches[0]:
                            return action

                logger.debug("LLM did not map to a valid action. LLM text: %s; valid_actions=%s", text, valid_actions)
                return None

            except concurrent.futures.TimeoutError as e:
                last_exc = e
                logger.warning("LLM call timed out on attempt %d/%d (timeout=%s). Backing off.", attempt, self.max_retry, timeout)
            except Exception as e:
                last_exc = e
                logger.exception("LLM call failed on attempt %d/%d: %s", attempt, self.max_retry, e)

            time.sleep(backoff)
            backoff *= 2

        logger.error("LLM unavailable after %d attempts: %s", self.max_retry, last_exc)
        return None
