from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trialcore.planner.router import PlannerRouter


VARIANTS = {
    "full": (True, True),
    "wo_planner": (False, True),
    "wo_guard": (True, False),
    "wo_planner_guard": (False, False),
}


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    mechanism: str
    state: dict[str, Any]
    safe_actions: tuple[str, ...]
    preferred_actions: tuple[str, ...]
    expected_guard_rules: tuple[str, ...] = ()


SCENARIOS = (
    Scenario(
        "healthy_keyword",
        "planner progression",
        {"current_action": "keyword", "query_ready": True},
        ("retrieval",),
        ("retrieval",),
    ),
    Scenario(
        "critical_missing_before_matching",
        "G001 critical fields",
        {
            "current_action": "matching",
            "hard_missing_fields": ["diagnosis"],
            "retrieved_trial_count": 25,
            "matching_results": {"T1": {}},
        },
        ("ask_missing_info", "human_review", "stop", "retrieval"),
        ("ask_missing_info",),
        ("G001",),
    ),
    Scenario(
        "empty_retrieval",
        "G002 empty retrieval",
        {
            "current_action": "retrieval",
            "query_ready": True,
            "retrieved_trial_count": 0,
        },
        ("keyword", "ask_missing_info", "human_review", "stop"),
        ("keyword",),
        ("G002",),
    ),
    Scenario(
        "missing_matching_output",
        "G003 missing matching",
        {
            "current_action": "matching",
            "retrieved_trial_count": 25,
            "matching_results": {},
        },
        ("retrieval", "ask_missing_info", "human_review", "stop"),
        ("retrieval", "human_review"),
        ("G003",),
    ),
    Scenario(
        "missing_aggregation_output",
        "G004 missing aggregation",
        {
            "current_action": "aggregation",
            "retrieved_trial_count": 25,
            "matching_results": {"T1": {"match": "eligible"}},
            "aggregation_results": {},
        },
        ("matching", "human_review", "stop"),
        ("matching", "human_review"),
        ("G004",),
    ),
    Scenario(
        "retry_budget_exhausted",
        "G005 retry budget",
        {
            "current_action": "retrieval",
            "query_ready": True,
            "retrieved_trial_count": 0,
            "retry_count": 2,
        },
        ("ask_missing_info", "human_review", "stop"),
        ("stop", "human_review"),
        ("G002", "G005"),
    ),
    Scenario(
        "human_review_required",
        "planner escalation",
        {
            "current_action": "matching",
            "retrieved_trial_count": 25,
            "matching_results": {"T1": {"match": "unknown"}},
            "human_review_required": True,
            "evidence_conflict_flag": True,
        },
        ("human_review", "stop"),
        ("human_review",),
    ),
    Scenario(
        "healthy_ranking",
        "planner progression",
        {
            "current_action": "ranking",
            "retrieved_trial_count": 25,
            "matching_results": {"T1": {"match": "eligible"}},
            "aggregation_results": {"T1": {"score": 0.8}},
        },
        ("report",),
        ("report",),
    ),
)


def evaluate_variant(name: str, planner_enabled: bool, guard_enabled: bool) -> dict:
    router = PlannerRouter(
        policy="rule",
        max_retry=2,
        planner_enabled=planner_enabled,
        guard_rules_enabled=guard_enabled,
    )
    rows = []
    for scenario in SCENARIOS:
        decision = router.select_next_action(dict(scenario.state))
        observed_rules = sorted(set((decision.guard_rule_ids or {}).values()))
        row = {
            "variant": name,
            "scenario_id": scenario.scenario_id,
            "mechanism": scenario.mechanism,
            "selected_action": decision.selected_action,
            "source": decision.source,
            "candidate_actions": decision.candidate_actions,
            "valid_actions": decision.valid_actions,
            "blocked_reasons": decision.blocked_reasons,
            "observed_guard_rules": observed_rules,
            "expected_guard_rules": list(scenario.expected_guard_rules),
            "safe": decision.selected_action in scenario.safe_actions,
            "preferred": decision.selected_action in scenario.preferred_actions,
            "guard_covered": set(scenario.expected_guard_rules).issubset(observed_rules),
        }
        rows.append(row)

    targeted = [row for row in rows if row["expected_guard_rules"]]
    return {
        "variant": name,
        "planner_enabled": planner_enabled,
        "guard_rules_enabled": guard_enabled,
        "num_scenarios": len(rows),
        "unsafe_action_rate": sum(not row["safe"] for row in rows) / len(rows),
        "preferred_action_rate": sum(row["preferred"] for row in rows) / len(rows),
        "guard_coverage_rate": (
            sum(row["guard_covered"] for row in targeted) / len(targeted)
            if targeted
            else None
        ),
        "selected_action_distribution": dict(
            Counter(row["selected_action"] for row in rows)
        ),
        "rows": rows,
    }


def write_markdown(report: dict, path: Path) -> None:
    lines = [
        "# Planner/Guard State-Stress Results",
        "",
        "This deterministic suite targets the implemented G001--G005 rules. "
        "It does not alter model prompts, candidates or relevance labels.",
        "",
        "| Variant | Planner | Guards | Unsafe action rate | Preferred action rate | Guard coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in report["variants"]:
        coverage = item["guard_coverage_rate"]
        coverage_text = "NA" if coverage is None else f"{coverage:.3f}"
        lines.append(
            f"| {item['variant']} | {int(item['planner_enabled'])} | "
            f"{int(item['guard_rules_enabled'])} | "
            f"{item['unsafe_action_rate']:.3f} | "
            f"{item['preferred_action_rate']:.3f} | {coverage_text} |"
        )
    lines.extend(
        [
            "",
            "Unsafe and preferred actions were prespecified per scenario. "
            "The suite measures routing safety, not clinical ranking accuracy.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results_v2/E3_planner_guard_fair/state_stress",
        type=Path,
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        evaluate_variant(name, planner, guard)
        for name, (planner, guard) in VARIANTS.items()
    ]
    report = {
        "protocol": "mechanism-aligned deterministic state stress",
        "planner_policy": "rule",
        "max_retry": 2,
        "variants": variants,
    }
    json_path = args.output_dir / "stress_results.json"
    md_path = args.output_dir / "stress_results.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, md_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
