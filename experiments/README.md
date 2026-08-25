# Experiments

The root Python files implement fixed-retrieval comparisons, top-k searches, and contribution ablations. Subdirectories contain exploratory ranking analyses and the planner/guard factorial study.

Primary comparisons should use the same retrieval output, candidate pool, qrels, and ranking evaluator. The `final_nk_rabc_paired.py` and `fixed_retrieval_paired_baselines.py` programs are designed around paired inputs so backbone or component changes do not silently change the candidate set.

`planner_guard_ablation/runtime_snapshot/` is an isolated historical runtime required by the guard ablation. To give that snapshot import priority while retaining access to the repository's `experiments` package, run from its directory with both paths on `PYTHONPATH`, for example:

```bash
ROOT="$(pwd)"
SNAPSHOT="$ROOT/experiments/planner_guard_ablation/runtime_snapshot"
cd "$SNAPSHOT"
PYTHONPATH="$SNAPSHOT:$ROOT" python -m experiments.planner_guard_ablation.run_online_ablation --help
```

All experiment outputs are generated artifacts and should remain outside version control.
