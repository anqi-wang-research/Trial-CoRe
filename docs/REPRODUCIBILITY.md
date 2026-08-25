# Reproducibility checklist

Record the following for each run:

- Trial CoRe Git commit and whether the worktree is clean;
- Python, PyTorch, CUDA, driver, and GPU versions;
- exact model identifiers or local model revisions;
- complete command and exported `TRIALCORE_*` settings, excluding secrets;
- dataset and qrels checksums;
- retrieval-index checksums;
- candidate pool, verification cutoff, retrieval depth, and fusion weights;
- planner policy, matching backend, retries, concurrency, and random seeds;
- start/end timestamps, runtime, peak GPU memory, and output directory;
- patient coverage and failures;
- any compatibility patch or deviation from the committed code.

Generated indexes and results are ignored by Git. Archive them separately with their configuration and checksums. Do not overwrite a completed run when changing a method or evaluation setting.

The `experiments/planner_guard_ablation/runtime_snapshot/` directory preserves the code snapshot used by that ablation. It is intentionally isolated from the primary package.
