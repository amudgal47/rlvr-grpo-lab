# ADR-003: JSON-Serialized Arrow Columns and Qwen3 VRAM Guardrails

- **Status:** Accepted
- **Date:** 2026-12-26
- **Context Commit:** `de08dd3` (`v0.1.1`)
- **Primary Sources:** `src/rlvr_lab/train/train_grpo.py`, `src/rlvr_lab/rewards/functions.py`

## Context

Two concrete failure modes affect TRL `GRPOTrainer` runs on single-GPU setups with heterogeneous coding-repair tasks:

1. **Apache Arrow schema crashes / `None`-padding:** Passing raw `setup_files: dict[str, str]` and `tests_files: dict[str, str]` into `datasets.Dataset.from_list(...)` forces Arrow to unify all filenames across tasks (`basket.py`, `db.py`, `math_utils.py`, etc.) into a single wide struct, padding missing keys with `None` or failing on heterogeneous dicts.
2. **VRAM exhaustion & silent bad checkpoints:** Training `Qwen/Qwen3-0.6B` with GRPO (`num_generations=4`) on constrained GPUs (e.g. Modal L4) risks OOM from padding mistakes, FP32 activations, un-fused cross-entropy kernels, or CUDA allocator fragmentation. Running unverified long jobs also wastes GPU budget and writes junk checkpoints on failure.

## Decision

1. **JSON-serialize file maps at dataset build time (`build_training_rows`):**
   - Replace `setup_files` / `tests_files` with `setup_files_json` / `tests_files_json` (`json.dumps(...)`).
   - Drop unused `gold_completion_json` from trainer rows.
   - Support both JSON-string columns and raw dicts (skipping `None` padded values) inside `_resolve_files_batch()` / `_normalize_file_map()`.
2. **Enforce mandatory pure-Python VRAM & tokenizer guardrails (`build_grpo_settings`):**
   - Default model `Qwen/Qwen3-0.6B` with LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `CAUSAL_LM`, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
   - `padding_side="left"` (with `pad_token = eos_token` fallback).
   - `bf16=True`, `use_liger_kernel=True`, `num_generations=4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_completion_length=512`.
   - Set both `PYTORCH_ALLOC_CONF=expandable_segments:True` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before importing CUDA/PyTorch (`apply_vram_env`).
   - Provide `--smoke-test` forcing `max_steps=2`, `save_strategy="no"`, and skipping `trainer.save_model()` / `tokenizer.save_pretrained()`.
3. **Keep heavy ML imports lazy:** Unit tests exercise `build_grpo_settings()`, `build_training_rows()`, `build_runcrate_command()`, and `build_modal_job_spec()` purely on CPU without requiring `torch`, `trl`, `liger-kernel`, or `modal`.

## Consequences

- **Positive:**
  - Homogeneous Arrow columns eliminate schema errors and `None`-filled filename structs when loading `data/train.jsonl` into `GRPOTrainer`.
  - All VRAM guardrails and launcher flags are unit-tested in CI/CPU before spending GPU time.
  - `--smoke-test` prevents saving partial or broken adapters during bring-up.
- **Negative / Tradeoffs:**
  - Slight per-step JSON deserialization overhead in the reward function (negligible compared to LLM generation and verifier execution).
  - Live GPU validation of `bf16`, `use_liger_kernel`, and allocator behavior on `Qwen/Qwen3-0.6B` is still **pending**; `enable_thinking=False` chat-template handling must also be verified if chat-templated prompts are adopted later.
