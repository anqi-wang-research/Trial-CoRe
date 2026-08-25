from __future__ import annotations

from pathlib import Path
from typing import Any

from .metrics import compute_average_path_length, compute_human_review_rate, compute_invalid_transition_rate, compute_stop_reason_distribution
from ..utils.io_utils import read_jsonl, write_json


class OfflineEvaluator:
    def evaluate_trajectory_file(self, path: str | Path) -> dict[str, Any]:
        rows = read_jsonl(path)
        final_rows = [r for r in rows if r.get("final")]
        return {
            "rows": len(rows),
            "final_rows": len(final_rows),
            "invalid_transition_rate": compute_invalid_transition_rate(rows),
            "human_review_rate": compute_human_review_rate(rows),
            "average_path_length": compute_average_path_length(final_rows),
            "stop_reason_distribution": compute_stop_reason_distribution(final_rows),
        }

    def export_report(self, report: dict[str, Any], output_path: str | Path) -> None:
        write_json(output_path, report)
