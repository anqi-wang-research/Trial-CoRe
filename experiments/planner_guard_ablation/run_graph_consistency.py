from __future__ import annotations

import argparse
import json
from pathlib import Path

from trialcore.graph import (
    _clear_downstream_from_keyword,
    _clear_downstream_from_matching,
    _clear_downstream_from_retrieval,
)


CASES = (
    (
        "keyword_rerun",
        _clear_downstream_from_keyword,
        ("retrieved_trial_ids", "matching_results", "aggregation_results", "ranked_results"),
    ),
    (
        "retrieval_rerun",
        _clear_downstream_from_retrieval,
        ("matching_results", "aggregation_results", "ranked_results"),
    ),
    (
        "matching_rerun",
        _clear_downstream_from_matching,
        ("aggregation_results", "ranked_results"),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results_v2/E3_planner_guard_fair/graph_consistency.json"),
    )
    args = parser.parse_args()
    stale_state = {
        "retrieved_trial_ids": ["OLD_TRIAL"],
        "matching_results": {"OLD_TRIAL": {"match": "eligible"}},
        "aggregation_results": {"OLD_TRIAL": {"score": 1.0}},
        "ranked_results": [{"trial_id": "OLD_TRIAL", "score": 1.0}],
    }
    rows = []
    for name, clear_fn, fields in CASES:
        update = clear_fn(dict(stale_state))
        failures = [field for field in fields if update.get(field)]
        rows.append(
            {
                "case": name,
                "checked_fields": list(fields),
                "stale_fields_after_clear": failures,
                "passed": not failures,
                "ownership": "graph-level downstream invalidation",
            }
        )
    report = {
        "scope": "graph consistency; not attributed to G001-G005 guards",
        "rows": rows,
        "pass_rate": sum(row["passed"] for row in rows) / len(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
