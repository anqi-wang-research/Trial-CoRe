from __future__ import annotations

from enum import Enum


class ActionName(str, Enum):
    KEYWORD = "keyword"
    RETRIEVAL = "retrieval"
    MATCHING = "matching"
    AGGREGATION = "aggregation"
    RANKING = "ranking"
    REPORT = "report"
    ASK_MISSING_INFO = "ask_missing_info"
    HUMAN_REVIEW = "human_review"
    STOP = "stop"


class StopReason(str, Enum):
    SUCCESS = "success"
    MISSING_INFO = "missing_info"
    HUMAN_REVIEW = "human_review"
    NO_CANDIDATE = "no_candidate"
    MAX_RETRY = "max_retry"
    ERROR = "error"
