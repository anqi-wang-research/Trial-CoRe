# Counterfactual Ranking v1

Offline, exploratory reranking of cached Trial CoRe workflow outputs. It does not call an LLM or overwrite official experiment outputs.

The analysis keeps unjudged trials in their original cutoff positions with relevance zero, uses full-qrels IDCG, and assigns zero metrics to missing patient rankings.

The eligibility_band_v2 method is experimental: it uses model-predicted matching labels as a proxy band and is not equivalent to oracle qrels grades.

Do not select the best formula on TREC test qrels and report that value as an unbiased benchmark. Freeze the formula on held-out validation or cross-track development, then evaluate once on the held-out track.
