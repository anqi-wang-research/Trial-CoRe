from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ActionDefinition:
    name: str
    description: str = ""
    allowed_next: list[str] = field(default_factory=list)


DEFAULT_ACTION_KB_PATH = Path(__file__).with_name("action_kb.yaml")


def load_action_kb(kb_path: str | Path | None = None) -> dict[str, ActionDefinition]:
    path = Path(kb_path) if kb_path else DEFAULT_ACTION_KB_PATH
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        name: ActionDefinition(
            name=name,
            description=str(cfg.get("description", "")),
            allowed_next=list(cfg.get("allowed_next", [])),
        )
        for name, cfg in (payload.get("actions", {}) or {}).items()
    }


def get_allowed_next_actions(action_kb: dict[str, ActionDefinition], current_action: str) -> list[str]:
    return list(action_kb.get(current_action, ActionDefinition(current_action)).allowed_next)
