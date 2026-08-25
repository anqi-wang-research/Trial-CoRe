from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.io_utils import append_jsonl


class CriterionTrajectoryLogger:
    def __init__(self, output_path: str | None) -> None:
        self.output_path = Path(output_path) if output_path else None
        if self.output_path:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, payload: dict[str, Any]) -> None:
        if not self.output_path:
            return
        append_jsonl(self.output_path, payload)
