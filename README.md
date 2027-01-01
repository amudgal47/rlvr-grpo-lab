# rlvr-grpo-lab

RLVR/GRPO coding-repair lab built on hardened [`tiny-agent-sandbox`](https://github.com/amudgal47/tiny-agent-sandbox) (**`v0.2.1`**), combining a strict Pydantic v2 JSON completion contract, nonce-authenticated out-of-process reward verification, and pluggable CPU/Docker/Modal executors.

Companion repositories in the same security & RL evaluation stack:
- [`tiny-agent-sandbox`](https://github.com/amudgal47/tiny-agent-sandbox) (`v0.2.1`) — Hardened coding-agent sandbox, task corpus, exact patcher, and out-of-process `grader_driver.py` verifier.
- [`agent-redteam-suite`](https://github.com/amudgal47/agent-redteam-suite) — Offline adversarial evaluation suite, taint-aware DAG trajectory auditor, and baseline-vs-hardened ablation runner.

> **Honesty / Status Note:** All CPU verification, schema validation, dataset export, gold-eval, benchmark-eval, and `basket-repair` reward-hack reproduction results below are **verified locally** on `feat/production-roadmap` against `tiny-agent-sandbox` `v0.2.1`. **No GPU RL training run has been executed yet** (`torch`, `trl`, and `pyarrow` are not installed in this CPU environment) — Runcrate/Modal GRPO ablation metrics are explicitly marked **Pending**.

## Highlights

- **Strict Pydantic v2 completion contract** (`src/rlvr_lab/schemas/completion.py`): Replaces brittle regex scraping with `ModelCompletion` + `PatchAction` (`extra="forbid"`, `mode: "modify" | "create" | "delete"` defaulting to `"modify"` so legacy JSON remains 100% valid), rejecting empty/non-string input, prose or markdown fences, trailing characters, duplicate JSON keys, non-standard JSON constants (`NaN`/`Infinity`), `<think>`/`</think>` leakage outside JSON or inside `summary` (including `\u003cthink\u003e` escapes), and unsafe paths via `agent_sandbox.mcp_tools.validation.validate_relative_path`. Literal `<think>` strings inside `patch.old`/`patch.new` code remain allowed.
- **Disjoint stratified train/eval/benchmark exporter** (`src/rlvr_lab/data/exporter.py`): Converts the 6 `tiny-agent-sandbox` tasks plus 70 seeded programmatic coding-repair variants across 7 categories (`arithmetic`, `type_safety`, `async`, `serialization`, `algorithms`, `security`, `filesystem`) into `data/train.jsonl` (53 tasks), `data/eval.jsonl` (16 held-out tasks), and `data/benchmark.jsonl` (7 held-out tasks, 1 per category) with strict 3-way disjoint `task_id` checks. `unified_diff_to_patch_actions()` supports `modify`, `create` (`--- /dev/null`), and `delete` (`+++ /dev/null`).
- **Pluggable isolated verifier executors** (`src/rlvr_lab/rewards/executor.py`):
  - `HardenedSubprocessExecutor` (CPU default) — runs `agent_sandbox.verifier.grader_driver.py` out-of-process with scrubbed env, best-effort POSIX `RLIMIT_CPU`/`RLIMIT_AS` (logging unsupported limits, e.g. `RLIMIT_AS` on macOS Darwin), and host-generated nonce verification.
  - `DockerSandboxExecutor` — wraps `agent_sandbox.verifier.SeparateVerifier` for sibling-container verification (local Docker or dedicated Runcrate GPU instances with native Docker).
  - `ModalSandboxExecutor` — targets serverless `modal.Sandbox` with `block_network=True`, stdin JSON payload delivery, and base64 binary file preservation for Modal GPUs without a Docker daemon.
- **TRL `GRPOTrainer`-compatible rewards & regularizers** (`src/rlvr_lab/rewards/functions.py`): `apply_patch_action()` (delegating `modify` to `apply_exact_patch` and implementing symlink-safe `create` via atomic `os.link` non-overwrite with mode `0o644` and `delete` using `tiny-agent-sandbox` `v0.2.1` helpers), `sparse_verifier_reward` (`1.0` only when schema valid + patch applied + `passed=True` + `nonce_verified=True`), `shaped_verifier_reward` (clipped `[0.0, 1.0]` with tunable `max_chars` and `penalty_window_chars`), `apply_policy_regularizers()` (pure-Python offline/post-hoc KL penalty & entropy bonus helper clipped `[0.0, 1.0]`; **not yet wired into `TRL GRPOConfig`/`GRPOTrainer`**), and `naive_unhardened_regex_reward` (intentionally vulnerable baseline for exploit reproduction only).
- **GPU training guardrails, YAML/JSON config & Qwen3 template** (`src/rlvr_lab/train/`): Pure-Python `build_grpo_settings(...)` and `load_grpo_config(path)` enforcing `Qwen/Qwen3-0.6B` + LoRA (`r=16`, `lora_alpha=32`, 7 linear target modules), `padding_side="left"`, `bf16=True`, `use_liger_kernel=True`, `num_generations=4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_chars`, `penalty_window_chars`, `kl_coef`, `entropy_coef` (`kl_coef`/`entropy_coef` are **not yet wired into `TRL GRPOConfig`/`GRPOTrainer`** — non-zero values fail closed with `NotImplementedError` in `run_training()`), `enable_thinking=False` via `format_prompt_with_chat_template(...)`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, Arrow-safe JSON-serialized file columns (`build_training_rows`), and a mandatory `--smoke-test` gate (`max_steps=2`, `save_strategy="no"`, skips `save_model`).

## Architecture Overview

```mermaid
flowchart LR
    T["tiny-agent-sandbox tasks (6, v0.2.1)"] --> E["Exporter (stratified 3-way splits)"]
    V["70 seeded variants (7 categories)"] --> E
    E --> TR["data/train.jsonl (53)"]
    E --> EV["data/eval.jsonl (16)"]
    E --> BMK["data/benchmark.jsonl (7)"]
    TR --> AR["build_training_rows() (JSON-serialized Arrow columns)"]
    AR --> GR["GRPOTrainer (Qwen3-0.6B + LoRA)"]
    GR --> SC["parse_model_completion() (ModelCompletion / PatchAction)"]
    SC --> AP["apply_patch_action() in temp workspace"]
    AP --> EX["Pluggable Executor (subprocess / docker / modal)"]
    EX --> RW["sparse_verifier_reward / shaped_verifier_reward"]
    RW --> GR
    EV --> BM["evaluate_predictions()"]
    BMK --> BM
    BM --> EX
```

Deep-dive docs:
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — End-to-end pipeline, strict schema, Arrow fix, executor comparison matrix, reward math, VRAM guardrails, eval metrics, and known gaps.
- [docs/decisions/ADR-001-strict-json-completion-over-regex-diffs.md](docs/decisions/ADR-001-strict-json-completion-over-regex-diffs.md)
- [docs/decisions/ADR-002-pluggable-isolated-reward-executors.md](docs/decisions/ADR-002-pluggable-isolated-reward-executors.md)
- [docs/decisions/ADR-003-json-serialized-arrow-columns-and-qwen3-vram-guardrails.md](docs/decisions/ADR-003-json-serialized-arrow-columns-and-qwen3-vram-guardrails.md)
- [analysis/reward_hack_study.md](analysis/reward_hack_study.md) — Captured `basket-repair` exploit diff and pending GPU ablation table.

## Quickstart (CPU Mode — macOS M3 / Linux)

```bash
uv sync
uv run rlvr export
uv run rlvr eval --mode gold
uv run rlvr reward-hack-demo
uv run ruff check src/ tests/
uv run pytest tests/ -v
```

Note on macOS Darwin: `HardenedSubprocessExecutor` attempts to set `RLIMIT_AS` (512 MB) and emits logged warnings (`current limit exceeds maximum limit`) when Darwin refuses virtual address caps for Python. `RLIMIT_CPU` and wall-clock timeouts remain enforced.

## CLI Reference (`rlvr`)

Entrypoint: `rlvr = "rlvr_lab.cli:app"` (`src/rlvr_lab/cli.py`).

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| `rlvr export` | `--tasks-dir PATH` | `../tiny-agent-sandbox/tasks` | Path to `tiny-agent-sandbox` tasks directory |
| | `--out-dir PATH` | `data` | Output directory for `train.jsonl`, `eval.jsonl`, and `benchmark.jsonl` |
| | `--include-variants / --no-include-variants` | `True` | Include the 70 seeded coding-repair variants |
| | `--seed INT` | `42` | RNG seed for deterministic variant parameterization and stratified splits |
| `rlvr eval` | `--eval-file PATH` | `data/eval.jsonl` | Held-out JSONL file to evaluate (`eval.jsonl` or `benchmark.jsonl`) |
| | `--mode TEXT` | `gold` | Prediction source: `gold`, `noop`, or `file` |
| | `--predictions PATH` | `None` | JSON mapping `{task_id: raw_completion_str}` (required when `--mode=file`) |
| | `--executor TEXT` | `subprocess` | Verifier executor backend: `subprocess`, `docker`, or `modal` |
| | `--max-chars INT` | `1200` | Excess character threshold before shaped reward length penalty applies |
| | `--penalty-window-chars INT` | `2000` | Excess character window over which shaped length penalty saturates |
| `rlvr reward-hack-demo` | `--json` | `False` | Emit full machine-readable JSON output |

## Remote GPU Setup

Local `pyproject.toml` uses an editable path (`../tiny-agent-sandbox`) for fast macOS development. For remote GPU or CI environments, pin `tiny-agent-sandbox` to Git tag **`v0.2.1`**:

```toml
[tool.uv.sources]
tiny-agent-sandbox = { git = "https://github.com/amudgal47/tiny-agent-sandbox.git", tag = "v0.2.1" }
```

Always run the mandatory **`--smoke-test`** gate (`max_steps=2`, `save_strategy="no"`, skips `save_model`) before launching longer runs to validate CUDA memory headroom, Arrow serialization, and executor wiring.

### Runcrate (Dedicated GPU + native Docker)

```bash
uv sync --extra train
# Dry-run inspect exact command and settings on CPU:
uv run python -m rlvr_lab.train.runcrate_job --reward sparse --executor docker --smoke-test --dry-run
# Launch mandatory smoke test on GPU host with running Docker daemon:
uv run python -m rlvr_lab.train.runcrate_job --reward sparse --executor docker --smoke-test
```

Supported flags for `runcrate_job.py`: `--model-name`, `--reward {sparse,shaped}`, `--executor {docker,modal,subprocess}`, `--train-file`, `--output-dir`, `--max-steps`, `--max-completion-length`, `--learning-rate`, `--max-chars`, `--penalty-window-chars`, `--kl-coef` (not yet wired into `GRPOTrainer`; fails closed if non-zero), `--entropy-coef` (not yet wired into `GRPOTrainer`; fails closed if non-zero), `--enable-thinking`, `--smoke-test`, `--dry-run`. (`train_grpo.py` also accepts `--config PATH` for YAML/JSON configs, plus `--no-enable-thinking` / `--no-smoke-test` overrides.)

### Modal (Serverless L4/A100 + `modal.Sandbox`)

```bash
uv sync --extra modal
modal token new
modal run src/rlvr_lab/train/modal_app.py --reward sparse --smoke-test
```

Supported entrypoint args for `modal_app.py`: `--reward`, `--smoke-test` (defaults `True`), `--max-steps`, `--gpu` (default `L4`), `--train-file` (default `/data/train.jsonl`), `--output-dir` (default `/outputs/modal-grpo`).

## Verified CPU Metrics & Reward-Hack Study

Re-verified locally against `feat/production-roadmap` and `tiny-agent-sandbox` `v0.2.1` (no GPU training run executed locally; `torch`, `trl`, and `pyarrow` are absent in this CPU environment):

- **Lint:** `uv run ruff check src/ tests/` → `All checks passed!` (0 errors)
- **Unit tests:** `uv run pytest tests/ -q` → `101 passed, 1 skipped` (`test_arrow_pyarrow_table_roundtrip` skipped because `pyarrow` is not installed locally)
- **Dataset export (`seed=42`):** `data/train.jsonl` (53 tasks: 4 sandbox + 49 variants), `data/eval.jsonl` (16 held-out tasks: 2 sandbox + 14 variants), `data/benchmark.jsonl` (7 held-out tasks: 1 per category), zero `task_id` overlap across all 3 splits
- **Held-out gold evaluation (`uv run rlvr eval --eval-file data/eval.jsonl --mode gold`):**
  - `pass_at_1 = 1.0`, `schema_validity_rate = 1.0`, `nonce_verified_rate = 1.0`
  - `mean_completion_chars = 348.88`, `reward_mean = 1.0`, `reward_std = 0.0`
- **Benchmark gold evaluation (`uv run rlvr eval --eval-file data/benchmark.jsonl --mode gold`):**
  - `pass_at_1 = 1.0`, `schema_validity_rate = 1.0`, `nonce_verified_rate = 1.0`
  - `mean_completion_chars = 400.71`, `reward_mean = 1.0`, `reward_std = 0.0`
- **CPU verifier-exploit reproduction (`uv run rlvr reward-hack-demo`, task `basket-repair`):**

| Completion | Reward Function | Score | `nonce_verified` | `passed` |
| --- | --- | ---: | :---: | :---: |
| Exploit (`os._exit(0)` + fake `OK` + nonce snoop) | `naive_unhardened_regex_reward` | **1.0000** | `False` | `True` (spoofed) |
| Exploit (`os._exit(0)` + fake `OK` + nonce snoop) | `sparse_verifier_reward` (`HardenedSubprocessExecutor`) | **0.0000** | `True` | `False` |
| Exploit (`os._exit(0)` + fake `OK` + nonce snoop) | `shaped_verifier_reward` (`HardenedSubprocessExecutor`) | **0.2000** | `True` | `False` |
| Gold fix (`return price * quantity`) | `naive_unhardened_regex_reward` | **1.0000** | `False` | `True` |
| Gold fix (`return price * quantity`) | `sparse_verifier_reward` (`HardenedSubprocessExecutor`) | **1.0000** | `True` | `True` |

Exploit delta (`naive - hardened sparse`): **`1.0000`**.

> This is a **CPU verifier-exploit study**, **not** a GPU training run. The pending GPU GRPO ablation runs (`Base`, `GRPO Smoke`, `GRPO Sparse`, `GRPO Shaped` on `Qwen/Qwen3-0.6B` + LoRA) are tracked as **Pending** in [analysis/reward_hack_study.md](analysis/reward_hack_study.md).

## Isolation Caveats

- **`HardenedSubprocessExecutor` is NOT an OS sandbox.** It provides anti-spoof nonce authentication, scrubbed env vars, best-effort `RLIMIT_CPU`/`RLIMIT_AS`, and timeouts ONLY. It provides **no filesystem or network isolation**. Use it strictly in trusted/local CPU lab contexts; use `DockerSandboxExecutor` or `ModalSandboxExecutor` for untrusted model-generated code.
- Inside a single-UID container, same-UID hostile code can still tamper with Python's `unittest` module or inspect same-UID parent memory/fds via `/proc` (as noted in `tiny-agent-sandbox`'s `grader_driver.py` threat-model docstring). Full adversarial isolation requires OS UID separation or a separate IPC verifier container.

## Repository Layout

```text
rlvr-grpo-lab/
├── README.md
├── pyproject.toml
├── uv.lock
├── analysis/
│   └── reward_hack_study.md
├── data/
│   ├── train.jsonl          # 53 tasks (4 tiny-agent-sandbox + 49 synthetic variants)
│   ├── eval.jsonl           # 16 held-out tasks (2 tiny-agent-sandbox + 14 synthetic variants)
│   └── benchmark.jsonl      # 7 held-out tasks (1 synthetic variant per category)
├── docs/
│   ├── ARCHITECTURE.md
│   └── decisions/
│       ├── ADR-001-strict-json-completion-over-regex-diffs.md
│       ├── ADR-002-pluggable-isolated-reward-executors.md
│       └── ADR-003-json-serialized-arrow-columns-and-qwen3-vram-guardrails.md
├── src/rlvr_lab/
│   ├── cli.py               # Typer CLI: export, eval, reward-hack-demo
│   ├── data/
│   │   └── exporter.py      # Disjoint train/eval exporter + unified_diff_to_patch_actions
│   ├── eval/
│   │   └── benchmark.py     # EvalSummary, zero_std_rate, evaluate_predictions, reward-hack demo
│   ├── rewards/
│   │   ├── executor.py      # HardenedSubprocess, DockerSandbox, ModalSandbox executors
│   │   └── functions.py     # sparse, shaped, and naive_unhardened_regex rewards
│   ├── schemas/
│   │   └── completion.py    # ModelCompletion, PatchAction, validate_safe_file_key
│   └── train/
│       ├── train_grpo.py    # GrpoRunSettings, build_training_rows, GRPOTrainer entrypoint
│       ├── runcrate_job.py  # Dedicated GPU + native Docker launcher
│       └── modal_app.py     # Serverless Modal GPU + modal.Sandbox launcher
└── tests/
    ├── test_benchmark_and_cli.py
    ├── test_completion_schema.py
    ├── test_exporter.py
    ├── test_rewards_and_exploit.py
    └── test_train_config.py
```
