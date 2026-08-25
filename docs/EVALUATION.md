# Evaluation protocol

The evaluator is implemented in `trialcore/evaluation/module_evaluator.py` and reads `dataset/<corpus>/qrels/test.tsv`. It accepts three-column (`qid`, `docid`, `rel`) and four-column (`qid`, placeholder, `docid`, `rel`) tab-separated qrels.

## Retrieval

Recall@k is graded recall:

```text
sum of positive qrels grades retrieved in the first k positions
----------------------------------------------------------------
sum of all positive qrels grades for the patient
```

The report includes Recall@10, @50, @100, and @500. Queries with zero positive relevance mass are excluded and counted separately.

## Matching

A qrels grade of at least 1 is positive. Matching F1 is reported in two views:

- `binary_metrics_micro.f1`: judged pairs in the actual matching candidate pool;
- `binary_metrics_macro_per_patient.f1`: the unweighted mean of per-patient F1 values.

The report also includes retrieval-conditioned diagnostics. These must not be substituted for matching-scope F1 without an explicit label.

## Ranking

- **NDCG@10** uses graded gain `2^rel - 1`; IDCG is computed from the full qrels set.
- **P@10** is `sum(top-10 grades) / (2 * 10)`, assuming qrels grades in `{0,1,2}`.
- **MRR@10** uses the first top-10 item with qrels grade at least 1.
- Unjudged trials remain in their original ranks and contribute grade 0.
- Patients without ranking output contribute zero to the main metrics.

The `conditional_metrics@10` block excludes missing ranking outputs and is diagnostic only. Use the main `metrics@10` block for strict comparisons.

## Required reporting

Alongside every result table, report the qrels source, number of qrels patients, number of patients with outputs, candidate-pool size, verification cutoff, retrieval depth, and whether the main or conditional metric block was used.
