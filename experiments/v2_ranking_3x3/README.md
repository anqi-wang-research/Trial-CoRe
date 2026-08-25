# V2 ranking: three datasets by three backbones

This directory contains offline reranking outputs generated with the production calibrated_weighted_v2 implementation in services/ranking_service.py.

No LLM is called. Existing experiment outputs are read only and are not overwritten.

Evaluation keeps unjudged trials at their original positions with relevance zero, applies the top-10 cutoff before qrels lookup, uses the full per-topic qrels for IDCG, and assigns zero metrics to missing rankings.

Comparability caveat: llama3-chat-merged uses the baseline criterion workflow with top_n 10, while Qwen2.5-14B and Qwen3-30B use the planner criterion workflow with top_n 25. Results therefore do not isolate backbone effects.
