from __future__ import annotations

import re

from .schema import Criterion


def parse_criteria_block(criteria_text: str, criterion_type: str) -> list[Criterion]:
    criteria_text = (criteria_text or "").replace("\r\n", "\n")

    # Fix: the previous logic discarded an entire chunk whenever it contained
    # "inclusion/exclusion criteria", which removed valid criteria when a heading
    # and its body shared one chunk. Remove only the heading prefix instead.
    cleaned_lines: list[str] = []
    header_re = re.compile(r"^\s*(inclusion|exclusion)\s+criteria?\s*[:：-]?\s*", re.IGNORECASE)
    for raw_line in criteria_text.split("\n"):
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        stripped = header_re.sub("", line).strip()
        if stripped:
            cleaned_lines.append(stripped)

    cleaned_text = "\n".join(cleaned_lines).strip()
    chunks = [c.strip() for c in cleaned_text.split("\n\n") if c.strip()]
    parsed: list[Criterion] = []
    idx = 0

    for chunk in chunks:
        text = chunk.strip()
        if not text:
            continue
        if len(text) < 5:
            continue
        parsed.append(Criterion(criterion_id=str(idx), criterion_type=criterion_type, text=text))
        idx += 1

    # Fallback: parse line by line when double-newline chunks are unavailable,
    # which is common for criteria formatted as lists.
    if not parsed and cleaned_text:
        for line in cleaned_text.split("\n"):
            text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if len(text) < 5:
                continue
            parsed.append(Criterion(criterion_id=str(idx), criterion_type=criterion_type, text=text))
            idx += 1

    return parsed


def parse_trial_criteria(trial: dict) -> list[Criterion]:
    return parse_criteria_block(trial.get("inclusion_criteria", ""), "inclusion") + parse_criteria_block(
        trial.get("exclusion_criteria", ""), "exclusion"
    )
