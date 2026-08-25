from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


VARIANTS = ("full", "wo_planner", "wo_guard", "wo_planner_guard")


def nested_get(obj: dict, *paths: tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = obj
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                break
            cur = cur[key]
        else:
            return cur
    return None


def locate_module_metrics(run_dir: Path) -> dict:
    paths = sorted(run_dir.glob("*_module_metrics.json"))
    if not paths:
        return {}
    return json.loads(paths[-1].read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-id", default="llama8b")
    parser.add_argument("--limit-tag", default="full")
    parser.add_argument("--retrieval-profile", default="clean")
    parser.add_argument(
        "--result-root",
        default="results_v2/E3_planner_guard_fair",
        type=Path,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or (
        args.result_root / "reports" / args.dataset / args.model_id / args.limit_tag
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for variant in VARIANTS:
        run_dir = (
            args.result_root
            / args.dataset
            / args.model_id
            / "criterion"
            / variant
            / args.retrieval_profile
            / args.limit_tag
        )
        summary_path = run_dir / "ablation_summary.json"
        if not summary_path.is_file():
            rows.append({"variant": variant, "status": "missing"})
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = locate_module_metrics(run_dir)
        ranking = metrics.get("ranking_evaluation", {})
        outcome = summary.get("outcome", {})
        workflow = summary.get("workflow_metrics", {})
        rows.append(
            {
                "variant": variant,
                "status": "complete",
                "patients": outcome.get("total"),
                "failed": outcome.get("failed"),
                "nDCG@10": nested_get(
                    ranking,
                    ("metrics@10", "NDCG@10"),
                    ("metrics@10", "nDCG@10"),
                ),
                "P@10": nested_get(ranking, ("metrics@10", "P@10")),
                "MRR@10": nested_get(ranking, ("metrics@10", "MRR@10")),
                "average_planning_steps": workflow.get("average_planning_steps"),
                "guard_trigger_rate": workflow.get("guard_trigger_rate"),
                "blocked_action_count": workflow.get("blocked_action_count"),
                "patients_with_errors": workflow.get("patients_with_errors"),
            }
        )

    report = {
        "dataset": args.dataset,
        "model_id": args.model_id,
        "limit_tag": args.limit_tag,
        "retrieval_profile": args.retrieval_profile,
        "rows": rows,
    }
    (output_dir / "ablation_table.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    headers = [
        "Variant", "Status", "Patients", "Failed", "nDCG@10", "P@10",
        "MRR@10", "Planning steps", "Guard trigger", "Blocked actions", "Errors",
    ]
    lines = [
        f"# Planner/Guard Ablation: {args.dataset} / {args.model_id}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        values = [
            row.get("variant"), row.get("status"), row.get("patients"),
            row.get("failed"), row.get("nDCG@10"), row.get("P@10"),
            row.get("MRR@10"), row.get("average_planning_steps"),
            row.get("guard_trigger_rate"), row.get("blocked_action_count"),
            row.get("patients_with_errors"),
        ]
        lines.append("| " + " | ".join(str(v) if v is not None else "NA" for v in values) + " |")
    (output_dir / "ablation_table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
