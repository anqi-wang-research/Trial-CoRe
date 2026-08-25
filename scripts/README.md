# Scripts

- `launch/`: vLLM OpenAI-compatible server launchers. Set `MODEL_PATH` before running.
- `reproduce/`: complete dataset, fixed-pool, grid-search, and ablation commands. Run scripts from any directory; they resolve the repository root automatically.
- `setup/`: optional ModelScope model-download helpers. Output locations are controlled by `TRIALCORE_QWEN14B_DIR` and `TRIALCORE_QWEN30B_DIR`.
- `tools/`: API connectivity and model-list diagnostics. Remote-provider scripts require credentials from environment variables.

The GPU identifiers and concurrency values in the historical reproduction scripts are defaults from the development environment. Override `CUDA_VISIBLE_DEVICES`, `PYTHON_BIN`, `VLLM_PYTHON_BIN`, and model paths for a different server without changing scientific parameters.
