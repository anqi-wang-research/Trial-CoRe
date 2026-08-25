from __future__ import annotations

from ..utils.logging_utils import get_logger


def get_event_logger(name: str = "trialcore_patient_workflow.events"):
    return get_logger(name)


def log_router_decision(logger, patient_id: str, current_action: str, valid_actions: list[str], selected_action: str) -> None:
    logger.info("[%s] router current=%s valid=%s selected=%s", patient_id, current_action, valid_actions, selected_action)


def log_guard_block(logger, patient_id: str, action: str, reason: str) -> None:
    logger.info("[%s] blocked action=%s reason=%s", patient_id, action, reason)


def log_service_summary(logger, patient_id: str, service_name: str, summary: dict) -> None:
    logger.info("[%s] %s summary=%s", patient_id, service_name, summary)
