# Dataset layout

Benchmark data are intentionally not committed. Prepare this layout:

```text
dataset/
  trial_info.json
  sigir/
    queries.jsonl
    corpus.jsonl
    qrels/test.tsv
  trec_2021/
    queries.jsonl
    corpus.jsonl
    qrels/test.tsv
  trec_2022/
    queries.jsonl
    corpus.jsonl
    qrels/test.tsv
```

Each query and corpus line is JSON. Queries require `_id` and `text`; corpus entries require `_id`, `title`, and `text`. `trial_info.json` supplies full trial metadata and eligibility criteria keyed by trial identifier. Qrels may contain three tab-separated fields (`qid`, `docid`, `rel`) or the conventional four fields (`qid`, `Q0`, `docid`, `rel`).

Obtain benchmark data from its authorized source, retain the original labels, and document checksums. Never commit identifiable patient data or licensed datasets.
