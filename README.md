# rlvr-grpo-lab

Phase 3 RLVR/GRPO coding-repair lab built on hardened [`tiny-agent-sandbox`](../tiny-agent-sandbox) (`v0.2.0`, commit `d6c02e9`).

## Highlights
- **Strict Pydantic v2 completion contract** (`src/rlvr_lab/schemas/completion.py`): replaces brittle regex scraping with `ModelCompletion` + `PatchAction`, rejecting `<think>` leakage, extra keys, markdown fences, duplicate JSON keys, trailing garbage, and unsafe paths via `agent_sandbox.mcp_tools.validation.validate_relative_path`.
- **Disjoint train/eval exporter** (`src/rlvr_lab/data/exporter.py`): exports the 6 `tiny-agent-sandbox` tasks plus 10 deterministic coding-repair variants into `data/train.jsonl` (10 tasks) and `data/eval.jsonl` (6 held-out tasks) with zero `task_id` leakage.
- **Pluggable isolated verifier executors** (`src/rlvr_lab/rewards/executor.py`):
  - `HardenedSubprocessExecutor` (CPU lab default, scrubbed env, best-effort `RLIMIT_CPU`/`RLIMIT_AS` with logged warnings when unsupported, nonce-authenticated `agent_sandbox.verifier.grader_driver.py`). **Isolation note:** provides anti-spoof and timeout hygiene ONLY — NOT OS filesystem or network isolation; use only in trusted/CPU-lab contexts or inside `DockerSandboxExecutor` / `ModalSandboxExecutor`.
  - `DockerSandboxExecutor` (wraps `agent_sandbox.verifier.SeparateVerifier`, local or Runcrate GPU)
  - `ModalSandboxExecutor` (serverless `modal.Sandbox` for Modal GPUs without a Docker daemon)
- **TRL `GRPOTrainer`-compatible rewards** (`src/rlvr_lab/rewards/functions.py`): `sparse_verifier_reward` (`1.0` only on valid schema + exact patch + `passed=True` + `nonce_verified=True`), `shaped_verifier_reward` (clipped `[0.0, 1.0]`), and `naive_unhardened_regex_reward` (exploit baseline only).
- **GPU training guardrails** (`src/rlvr_lab/train/`): `Qwen/Qwen3-0.6B` + LoRA (`r=16`, `lora_alpha=32`), `padding_side="left"`, `bf16=True`, `use_liger_kernel=True`, `num_generations=4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, plus `--smoke-test` (`max_steps=2`).

## Local CPU Setup (macOS M3 / Linux)

```bash
uv sync
uv run rlvr export
uv run rlvr eval --mode gold
uv run rlvr reward-hack-demo
uv run ruff check src/ tests/
uv run pytest tests/ -v
```

> **Remote GPU / CI dependency note:** `pyproject.toml` uses an editable local path (`../tiny-agent-sandbox`) for fast local development on macOS. For remote GPU or CI environments, pin `tiny-agent-sandbox` to Git tag **`v0.2.0`** (commit `d6c02e9`):
> ```toml
> [tool.uv.sources]
> tiny-agent-sandbox = { git = "https://github.com/<org>/tiny-agent-sandbox.git", tag = "v0.2.0" }
> ```

## GPU Training Launchers

### Runcrate (Dedicated GPU + native Docker)
```bash
uv sync --extra train
uv run python -m rlvr_lab.train.runcrate_job --reward sparse --executor docker --smoke-test
```

### Modal (Serverless L4/A100 + `modal.Sandbox`)
```bash
uv sync --extra modal
modal token new
modal run src/rlvr_lab/train/modal_app.py --reward sparse --smoke-test
```

See [analysis/reward_hack_study.md](analysis/reward_hack_study.md) for the reproduced CPU verifier-exploit study and pending GPU ablation table.
