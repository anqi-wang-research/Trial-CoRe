# Trial CoRe

Trial CoRe is a reproducible, two-stage clinical-trial matching pipeline. It combines hybrid retrieval with coarse-to-fine eligibility screening, criterion-aware verification, evidence aggregation, and final ranking. The repository also includes fixed-pool ablations and strict qrels-based evaluation for SIGIR and TREC Clinical Trials datasets.

## Pipeline

```text
patient narrative
  -> condition/keyword extraction
  -> BM25 + MedCPT retrieval (weighted reciprocal-rank fusion)
  -> stage-1 trial screening over a fixed candidate pool
  -> stage-2 criterion verification for the top-k candidates
  -> evidence aggregation
  -> ranked trial list
  -> strict qrels-based evaluation
```

The default two-stage experiment uses a downstream candidate pool of 25, verifies the top 10 candidates, and retains a retrieval list of 500 for Recall@500. These values are explicit command-line arguments in the reproduction scripts and should remain fixed when comparing model backbones.

## Repository layout

```text
trialcore/                 Core workflow package
experiments/                Ablations, fixed-pool comparisons, and grid searches
scripts/launch/             Local vLLM launchers
scripts/reproduce/          Dataset and backbone reproduction scripts
scripts/setup/              Optional model download helpers
scripts/tools/              API diagnostics
tests/                      Logic and evaluation regression tests
dataset/                    User-provided benchmark data (not committed)
retrieval_index/            Generated BM25/MedCPT indexes (not committed)
docs/                       Architecture, evaluation, and reproducibility notes
```

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/Wanganqi77777/Trial-CoRe.git
cd Trial-CoRe
conda env create -f environment.yml
conda activate trialcore
python -m pip install -e .
python -m nltk.downloader punkt punkt_tab
```

For a lighter environment, create your own Python 3.11 environment and run `python -m pip install -r requirements.txt`.

`requirements-observed.txt` records the principal package versions in the source server environment. It is an audit snapshot rather than a guaranteed cross-platform lock file.

## Configuration

Copy `.env.example` into your environment manager and set the variables you need. Do not commit credentials.

For an OpenAI-compatible local endpoint:

```bash
export TRIALCORE_API_BASE_URL=http://127.0.0.1:8000/v1
export TRIALCORE_API_KEY=local-vllm
export TRIALCORE_MEDCPT_ARTICLE_MODEL=ncbi/MedCPT-Article-Encoder
export TRIALCORE_MEDCPT_QUERY_MODEL=ncbi/MedCPT-Query-Encoder
```

## Data

Place each benchmark under `dataset/<corpus>/` as documented in [dataset/README.md](dataset/README.md). Required files are:

```text
dataset/<corpus>/queries.jsonl
dataset/<corpus>/corpus.jsonl
dataset/<corpus>/qrels/test.tsv
dataset/trial_info.json
```

The datasets and model weights are not redistributed in this repository.

## Minimal two-stage run

Start a compatible model endpoint, then run from the repository root:

```bash
python -m trialcore.run_dataset \
  trec_2021 \
  Qwen2.5-14B-Instruct \
  Qwen2.5-14B-Instruct \
  Qwen2.5-14B-Instruct \
  --mode planner \
  --planner-policy rule \
  --matching-backend two_stage \
  --top-n 25 \
  --verification-top-k 10 \
  --retrieval-eval-top-n 500 \
  --retrieval-k 20 \
  --bm25-wt 1 \
  --medcpt-wt 1 \
  --criterion-path-samples 1 \
  --criterion-enable-retry \
  --compact-output \
  --output-dir results/trec_2021_qwen14b
```

The first run builds reusable files in `retrieval_index/`. Results and module metrics are written to the selected output directory.

## Evaluation outputs

The workflow emits strict, coverage-aware metrics from the same qrels and patient set:

- graded Recall@10/50/100/500 for retrieval;
- micro and macro trial-level Matching F1;
- NDCG@10, graded P@10, MRR@10, and Recall@10 for ranking;
- explicit coverage diagnostics and zero-valued ranking metrics for missing patients.

See [docs/EVALUATION.md](docs/EVALUATION.md) before comparing methods. Candidate pools, qrels, missing-patient handling, and cutoffs must be identical.

## Reproducing experiments

The main fixed configuration is in `scripts/reproduce/run_two_stage_14b_insured.sh`. Backbone-specific and fixed-retrieval comparisons are under `scripts/reproduce/`; grid searches and ablations are under `experiments/`. Scripts preserve the experiment parameters used during development while accepting portable environment paths.

## Scope and safety

This is research software, not a clinical decision system. It must not be used to make enrollment or treatment decisions without qualified human review. Do not commit protected health information, private patient narratives, API keys, model weights, or licensed benchmark files.

## License and attribution

Trial CoRe is released under the [MIT License](LICENSE). Portions were adapted from prior public research software; see [THIRD_PARTY.md](THIRD_PARTY.md) for provenance and attribution.

If you use this repository in research, cite it using [CITATION.cff](CITATION.cff) and cite the datasets, backbone models, and third-party methods used in your experiment.
