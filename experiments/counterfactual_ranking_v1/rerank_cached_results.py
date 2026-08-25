#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open(encoding='utf-8') as handle:
        header = next(handle, None)
        for line in handle:
            parts = line.rstrip().split('\t')
            if len(parts) != 3:
                continue
            query_id, trial_id, grade = parts
            qrels.setdefault(query_id, {})[trial_id] = float(grade)
    return qrels


def gain(grade: float) -> float:
    return 2.0 ** grade - 1.0


def dcg(grades: list[float], k: int = 10) -> float:
    return sum(gain(grade) / math.log2(index + 2) for index, grade in enumerate(grades[:k]))


def metrics_for_order(trial_ids: list[str], qrels: dict[str, float], k: int = 10) -> dict[str, float]:
    top_ids = trial_ids[:k]
    grades = [qrels.get(trial_id, 0.0) for trial_id in top_ids]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal, k)
    ndcg = dcg(grades, k) / ideal_dcg if ideal_dcg else 0.0
    p_at_k = sum(grades) / (2.0 * k)
    rr = 0.0
    for index, grade in enumerate(grades, start=1):
        if grade >= 1.0:
            rr = 1.0 / index
            break
    total_mass = sum(qrels.values())
    recall = sum(grades) / total_mass if total_mass else 0.0
    return {'NDCG@10': ndcg, 'P@10': p_at_k, 'MRR@10': rr, 'Recall@10': recall}


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def aggregation_utility(item: dict[str, Any]) -> float:
    value = safe_float(item.get('aggregation_score'))
    # Cached legacy outputs store (R+E)/100 in [0,2]. Current v2 stores [0,1].
    if value > 1.0 or 'score_version' not in item:
        value /= 2.0
    return max(0.0, min(value, 1.0))


def matching_signed(item: dict[str, Any]) -> float:
    return max(-1.0, min(safe_float(item.get('matching_score')), 1.0))


def matching_v2(item: dict[str, Any]) -> float:
    return (matching_signed(item) + 1.0) / 2.0


def retrieval_value(item: dict[str, Any]) -> float:
    return max(0.0, safe_float(item.get('retrieval_score')))


def rank_percentiles(items: list[dict[str, Any]]) -> dict[str, float]:
    ordered = sorted(items, key=lambda item: (-retrieval_value(item), str(item.get('trial_id', ''))))
    denominator = max(len(ordered) - 1, 1)
    return {
        str(item.get('trial_id')): 1.0 - index / denominator
        for index, item in enumerate(ordered)
    }


def score_weighted(item: dict[str, Any], weights: tuple[float, float, float]) -> float:
    agg_weight, match_weight, retrieval_weight = weights
    return (
        agg_weight * aggregation_utility(item)
        + match_weight * matching_v2(item)
        + retrieval_weight * retrieval_value(item)
    )


def score_neutral_signed(item: dict[str, Any]) -> float:
    return (
        0.60 * aggregation_utility(item)
        + 0.25 * matching_signed(item)
        + 0.15 * retrieval_value(item)
    )


def eligibility_band(item: dict[str, Any]) -> int:
    match = matching_signed(item)
    label = str(item.get('match_label', '')).strip().lower()
    if match < 0.0 or label in {'no', 'excluded', 'not included'}:
        return 0
    if match > 0.0 or label in {'yes', 'included', 'not excluded'}:
        return 2
    return 1


def order_items(items: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    if method == 'legacy_cached_order':
        return list(items)

    weight_schemes = {
        'v2_60_25_15': (0.60, 0.25, 0.15),
        'weighted_50_35_15': (0.50, 0.35, 0.15),
        'weighted_45_40_15': (0.45, 0.40, 0.15),
        'weighted_50_25_25': (0.50, 0.25, 0.25),
        'weighted_40_40_20': (0.40, 0.40, 0.20),
    }
    if method in weight_schemes:
        weights = weight_schemes[method]
        return sorted(
            items,
            key=lambda item: (
                -score_weighted(item, weights),
                -retrieval_value(item),
                str(item.get('trial_id', '')),
            ),
        )
    if method == 'neutral_signed_60_25_15':
        return sorted(
            items,
            key=lambda item: (
                -score_neutral_signed(item),
                -retrieval_value(item),
                str(item.get('trial_id', '')),
            ),
        )
    if method == 'eligibility_band_v2':
        return sorted(
            items,
            key=lambda item: (
                -eligibility_band(item),
                -score_weighted(item, (0.60, 0.25, 0.15)),
                -retrieval_value(item),
                str(item.get('trial_id', '')),
            ),
        )
    if method == 'rank_retrieval_60_25_15':
        percentiles = rank_percentiles(items)
        return sorted(
            items,
            key=lambda item: (
                -(
                    0.60 * aggregation_utility(item)
                    + 0.25 * matching_v2(item)
                    + 0.15 * percentiles.get(str(item.get('trial_id')), 0.0)
                ),
                str(item.get('trial_id', '')),
            ),
        )
    raise ValueError(f'Unknown method: {method}')


METHODS = [
    'legacy_cached_order',
    'v2_60_25_15',
    'weighted_50_35_15',
    'weighted_45_40_15',
    'weighted_50_25_25',
    'weighted_40_40_20',
    'neutral_signed_60_25_15',
    'eligibility_band_v2',
    'rank_retrieval_60_25_15',
]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_track(input_path: Path, qrels_path: Path, output_dir: Path) -> dict[str, Any]:
    rows = {str(row.get('patient_id')): row for row in load_jsonl(input_path)}
    qrels = load_qrels(qrels_path)
    accumulators = {
        method: {metric: [] for metric in ('NDCG@10', 'P@10', 'MRR@10', 'Recall@10')}
        for method in METHODS
    }
    per_query: list[dict[str, Any]] = []
    ranked_queries = 0

    for query_id, judgments in qrels.items():
        items = rows.get(query_id, {}).get('ranked_results', [])
        items = items if isinstance(items, list) else []
        if items:
            ranked_queries += 1
        query_report: dict[str, Any] = {
            'query_id': query_id,
            'candidate_count': len(items),
            'methods': {},
        }
        for method in METHODS:
            ordered = order_items(items, method)
            trial_ids = [str(item.get('trial_id')) for item in ordered if item.get('trial_id')]
            metrics = metrics_for_order(trial_ids, judgments)
            query_report['methods'][method] = {
                **metrics,
                'top10': trial_ids[:10],
            }
            for metric, value in metrics.items():
                accumulators[method][metric].append(value)
        per_query.append(query_report)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'per_query.jsonl').open('w', encoding='utf-8') as handle:
        for row in per_query:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    metrics = {
        'input': str(input_path.resolve()),
        'qrels': str(qrels_path.resolve()),
        'num_qrels_queries': len(qrels),
        'num_ranked_queries': ranked_queries,
        'missing_ranking_policy': 'zero',
        'unjudged_relevance': 0.0,
        'ranking_cutoff_before_qrels_lookup': True,
        'methods': {
            method: {metric: mean(values) for metric, values in metric_values.items()}
            for method, metric_values in accumulators.items()
        },
    }
    (output_dir / 'metrics.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description='Offline counterfactual ranking over cached Trial CoRe outputs.')
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--qrels-root', type=Path, required=True)
    parser.add_argument('--tracks', nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    summaries: dict[str, Any] = {}
    for track in args.tracks:
        input_path = args.input_root / f'ranking_results_{track}.jsonl'
        qrels_path = args.qrels_root / track / 'qrels' / 'test.tsv'
        summaries[track] = evaluate_track(input_path, qrels_path, args.output_dir / track)

    cross_track: dict[str, dict[str, float]] = {}
    for method in METHODS:
        cross_track[method] = {}
        for metric in ('NDCG@10', 'P@10', 'MRR@10', 'Recall@10'):
            cross_track[method][metric] = mean([
                summaries[track]['methods'][method][metric]
                for track in args.tracks
            ])

    summary = {
        'analysis_version': 'counterfactual_ranking_v1',
        'scientific_warning': (
            'Exploratory analysis over cached test-track outputs. Do not report the best test-set '
            'formula as an unbiased benchmark result; freeze a formula using held-out validation.'
        ),
        'tracks': summaries,
        'cross_track_macro_average': cross_track,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    print(json.dumps(cross_track, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
