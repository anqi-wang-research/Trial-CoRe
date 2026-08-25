#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any

from trialcore.evaluation.module_evaluator import _evaluate_ranking
from trialcore.services.ranking_service import (
    COMPONENT_WEIGHTS,
    RANKING_SCORE_VERSION,
    rank_trials_for_patient,
)

TRACKS = ('sigir', 'trec_2021', 'trec_2022')


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f'Expected JSON object in {path}')
    return data


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open(encoding='utf-8') as handle:
        next(handle, None)
        for line in handle:
            parts = line.rstrip().split('\t')
            if len(parts) != 3:
                continue
            query_id, trial_id, score = parts
            qrels.setdefault(query_id, {})[trial_id] = float(score)
    if not qrels:
        raise ValueError(f'No qrels loaded from {path}')
    return qrels


def unique_glob(pattern: str) -> Path:
    matches = [Path(path) for path in glob.glob(pattern, recursive=True) if not path.endswith('_module_metrics.json')]
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly one input for {pattern}, found {len(matches)}: {matches}')
    return matches[0]


def resolve_input(backbone: str, root: Path, track: str) -> Path:
    if backbone == 'llama3-chat-merged':
        pattern = str(
            root
            / f'patient_level_workflow_full_baseline_rule_{track}_topn10_eval500_rk20_bm251_medcpt1_mbcriterion_llama3-chat-merged_latest_llama3-chat-merged_latest_llama3-chat-merged_latest.json'
        )
        return unique_glob(pattern)
    if backbone == 'qwen2.5-14b':
        pattern = str(root / f'patient_level_workflow_full_planner_rule_{track}_topn25_eval500_rk20_bm251_medcpt1_mbcriterion_Qwen2.5-14B-Instruct_Qwen2.5-14B-Instruct_Qwen2.5-14B-Instruct.json')
        return unique_glob(pattern)
    if backbone == 'qwen3-30b':
        pattern = str(root / f'patient_level_workflow_full_planner_rule_{track}_topn25_eval500_rk20_bm251_medcpt1_mbcriterion_Qwen3-30B-Instruct_Qwen3-30B-Instruct_Qwen3-30B-Instruct.json')
        return unique_glob(pattern)
    raise ValueError(f'Unsupported backbone: {backbone}')


def rerank_patient(patient: dict[str, Any]) -> list[dict[str, Any]]:
    return rank_trials_for_patient(
        matching_results=patient.get('matching_results', {}) or {},
        aggregation_results=patient.get('aggregation_results', {}) or {},
        retrieval_scores=patient.get('retrieval_scores', {}) or {},
        candidate_trial_ids=patient.get('candidate_trial_ids', []) or [],
        verbose=False,
    )


def rerank_dataset(
    backbone: str,
    input_path: Path,
    qrels_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    source = read_json(input_path)
    qrels = load_qrels(qrels_path)
    reranked: dict[str, dict[str, Any]] = {}

    output_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = output_dir / 'ranking_results_v2.jsonl'
    with ranking_path.open('w', encoding='utf-8') as handle:
        for query_id in qrels:
            patient = source.get(query_id, {})
            ranked_results = rerank_patient(patient) if isinstance(patient, dict) else []
            row = {
                'patient_id': query_id,
                'score_version': RANKING_SCORE_VERSION,
                'ranked_results': ranked_results,
            }
            reranked[query_id] = row
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    ranking_eval = _evaluate_ranking(reranked, qrels)
    nonempty = sum(bool(row['ranked_results']) for row in reranked.values())
    candidate_counts = [len(row['ranked_results']) for row in reranked.values() if row['ranked_results']]
    metrics = {
        'backbone': backbone,
        'input_path': str(input_path.resolve()),
        'qrels_path': str(qrels_path.resolve()),
        'score_version': RANKING_SCORE_VERSION,
        'component_weights': COMPONENT_WEIGHTS,
        'num_qrels_topics': len(qrels),
        'num_source_patients': len(source),
        'num_ranked_topics': nonempty,
        'num_missing_rankings': len(qrels) - nonempty,
        'avg_ranked_candidates_nonempty': (
            sum(candidate_counts) / len(candidate_counts) if candidate_counts else 0.0
        ),
        'ranking_evaluation': ranking_eval,
    }
    (output_dir / 'metrics_v2.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description='Re-rank three cached backbones with calibrated_weighted_v2.')
    parser.add_argument('--llama-root', type=Path, required=True)
    parser.add_argument('--qwen14-root', type=Path, required=True)
    parser.add_argument('--qwen30-root', type=Path, required=True)
    parser.add_argument('--qrels-root', type=Path, required=True)
    parser.add_argument('--tracks', nargs='+', choices=TRACKS, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    roots = {
        'llama3-chat-merged': args.llama_root,
        'qwen2.5-14b': args.qwen14_root,
        'qwen3-30b': args.qwen30_root,
    }
    all_metrics: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for backbone, root in roots.items():
        all_metrics[backbone] = {}
        for track in args.tracks:
            input_path = resolve_input(backbone, root, track)
            qrels_path = args.qrels_root / track / 'qrels' / 'test.tsv'
            metrics = rerank_dataset(
                backbone=backbone,
                input_path=input_path,
                qrels_path=qrels_path,
                output_dir=args.output_dir / backbone / track,
            )
            all_metrics[backbone][track] = metrics
            rank_metrics = metrics['ranking_evaluation']['metrics@10']
            rows.append({
                'backbone': backbone,
                'dataset': track,
                'workflow_mode': 'baseline' if backbone == 'llama3-chat-merged' else 'planner',
                'candidate_top_n': 10 if backbone == 'llama3-chat-merged' else 25,
                'qrels_topics': metrics['num_qrels_topics'],
                'ranked_topics': metrics['num_ranked_topics'],
                'NDCG@10': rank_metrics['NDCG@10'],
                'P@10': rank_metrics['P@10'],
                'MRR@10': rank_metrics['MRR@10'],
                'Recall@10': rank_metrics['Recall@10'],
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'score_version': RANKING_SCORE_VERSION,
        'component_weights': COMPONENT_WEIGHTS,
        'comparability_warning': (
            'llama3-chat-merged uses baseline criterion workflow with top_n=10; '
            'Qwen backbones use planner criterion workflow with top_n=25. '
            'Differences must not be attributed solely to backbone choice.'
        ),
        'results': all_metrics,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    with (args.output_dir / 'metrics_table.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
