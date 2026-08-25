# Architecture

Trial CoRe separates candidate discovery from expensive eligibility verification.

1. **Keyword extraction** converts a patient narrative into normalized condition queries.
2. **Hybrid retrieval** searches BM25 and MedCPT indexes independently and combines ranks with weighted reciprocal-rank fusion.
3. **Fixed candidate pool** retains `top_n` trials for downstream matching while preserving up to `retrieval_eval_top_n` identifiers for retrieval evaluation.
4. **Stage-1 screening** produces coarse relevance and eligibility signals for every candidate.
5. **Stage-2 verification** applies criterion-aware reasoning to the first `verification_top_k` stage-1 candidates.
6. **Aggregation** merges patient evidence used by matching and ranking.
7. **Ranking** maps relevance and eligibility outputs to a final ordered list.
8. **Evaluation** scores retrieval, matching, and ranking against one qrels file with explicit coverage reporting.

The workflow graph supports a fixed baseline path and a guarded planner path. The rule planner is the default in the primary two-stage script; LLM and hybrid planner policies are retained for controlled experiments.

## Comparability invariants

For backbone comparisons, keep all of the following identical:

- corpus, queries, and qrels;
- retrieval index and retrieval weights;
- candidate pool (`top_n`);
- verification cutoff (`verification_top_k`);
- ranking cutoff and missing-patient policy;
- prompt and score parsing code;
- random seeds and retry policy, when applicable.

Changing any of these creates a different experimental condition and must be reported separately.
