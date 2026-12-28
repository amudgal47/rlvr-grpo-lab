# rlvr-grpo-lab

RLVR/GRPO coding-repair lab built on hardened [`tiny-agent-sandbox`](https://github.com/amudgal47/tiny-agent-sandbox) (**`v0.2.1`**, commit `ff8476e`), combining a strict Pydantic v2 JSON completion contract, nonce-authenticated out-of-process reward verification, and pluggable CPU/Docker/Modal executors.

Companion repositories in the same security & RL evaluation stack:
- [`tiny-agent-sandbox`](https://github.com/amudgal47/tiny-agent-sandbox) (`v0.2.1`, `ff8476e`) — Hardened coding-agent sandbox, task corpus, exact patcher, and out-of-process `grader_driver.py` verifier.
- [`agent-redteam-suite`](https://github.com/amudgal47/agent-redteam-suite) — Offline adversarial evaluation suite, taint-aware DAG trajectory auditor, and baseline-vs-hardened ablation runner.

> **Honesty / Status Note:** All CPU verification, schema validation, dataset export, gold-eval, and `basket-repair` reward-hack reproduction results below are **verified locally** at `HEAD` (`de08dd3`, tag `v0.1.1`) against `tiny-agent-sandbox` `v0.2.1` (`ff8476e`). **No GPU RL training run has been executed yet** — Runcrate/Modal GRPO ablation metrics are explicitly marked **Pending**.

## Highlights

- **Strict Pydantic v2 completion contract** (`src/rlvr_lab/schemas/completion.py`): Replaces brittle regex scraping with `ModelCompletion` + `PatchAction` (`extra="forbid"`), rejecting empty/non-string input, prose or markdown fences, trailing characters, duplicate JSON keys, non-standard JSON constants (`NaN`/`Infinity`), `<think>`/`</think>` leakage outside JSON or inside `summary` (including `\u003cthink\u003e` escapes), and unsafe paths via `agent_sandbox.mcp_tools.validation.validate_relative_path`. Literal `<think>` strings inside `patch.old`/`patch.new` code remain allowed.
- **Disjoint train/eval exporter** (`src/rlvr_lab/data/exporter.py`): Converts the 6 `tiny-agent-sandbox` tasks plus 10 deterministic programmatic coding-repair variants into `data/train.jsonl` (10 tasks) and `data/eval.jsonl` (6 held-out tasks) with strict disjoint `task_id` checks.
- **Pluggable isolated verifier executors** (`src/rlvr_lab/rewards/executor.py`):
  - `HardenedSubprocessExecutor` (CPU default) — runs `agent_sandbox.verifier.grader_driver.py` out-of-process with scrubbed env, best-effort POSIX `RLIMIT_CPU`/`RLIMIT_AS` (logging unsupported limits, e.g. `RLIMIT_AS` on macOS Darwin), and host-generated nonce verification.
  - `DockerSandboxExecutor` — wraps `agent_sandbox.verifier.SeparateVerifier` for sibling-container verification (local Docker or dedicated Runcrate GPU instances with native Docker).
  - `ModalSandboxExecutor` — targets serverless `modal.Sandbox` with `block_network=True`, stdin JSON payload delivery, and base64 binary file preservation for Modal GPUs without a Docker daemon.
- **TRL `GRPOTrainer`-compatible rewards** (`src/rlvr_lab/rewards/functions.py`): `sparse_verifier_reward` (`1.0` only when schema valid + exact patch applied + `passed=True` + `nonce_verified=True`), `shaped_verifier_reward` (clipped `[0.0, 1.0]`), and `naive_unhardened_regex_reward` (intentionally vulnerable baseline for exploit reproduction only).
- **GPU training guardrails** (`src/rlvr_lab/train/`): Pure-Python `build_grpo_settings(...)` enforcing `Qwen/Qwen3-0.6B` + LoRA (`r=16`, `lora_alpha=32`, 7 linear target modules), `padding_side="left"`, `bf16=True`, `use_liger_kernel=True`, `num_generations=4`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, Arrow-safe JSON-serialized file columns (`build_training_rows`), and a mandatory `--smoke-test` gate (`max_steps=2`, `save_strategy="no"`, skips `save_model`).

## Architecture Overview

```mermaid
flowchart LR
    T["tiny-agent-sandbox tasks (v0.2.1)"] --> E["Exporter (disjoint splits)"]
    V["10 deterministic variants"] --> E
    E --> TR["data/train.jsonl (10)"]
    E --> EV["data/eval.jsonl (6)"]
    TR --> AR["build_training_rows() (JSON-serialized Arrow columns)"]
    AR --> GR["GRPOTrainer (Qwen3-0.6B + LoRA)"]
    GR --> SC["parse_model_completion() (ModelCompletion / PatchAction)"]
    SC --> AP["apply_exact_patch() in temp workspace"]
    AP --> EX["Pluggable Executor (subprocess / docker / modal)"]
    EX --> RW["sparse_verifier_reward / shaped_verifier_reward"]
    RW --> GR
    EV --> BM["evaluate_predictions()"]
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
| | `--out-dir PATH` | `data` | Output directory for `train.jsonl` and `eval.jsonl` |
| | `--include-variants / --no-include-variants` | `True` | Include the 10 deterministic coding-repair variants |
| `rlvr eval` | `--eval-file PATH` | `data/eval.jsonl` | Held-out JSONL file to evaluate |
| | `--mode TEXT` | `gold` | Prediction source: `gold`, `noop`, or `file` |
| | `--predictions PATH` | `None` | JSON mapping `{task_id: raw_completion_str}` (required when `--mode=file`) |
| | `--executor TEXT` | `subprocess` | Verifier executor backend: `subprocess`, `docker`, or `modal` |
| `rlvr reward-hack-demo` | `--json` | `False` | Emit full machine-readable JSON output |

## Remote GPU Setup

Local `pyproject.toml` uses an editable path (`../tiny-agent-sandbox`) for fast macOS development. For remote GPU or CI environments, pin `tiny-agent-sandbox` to Git tag **`v0.2.1`** (`ff8476e`):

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

Supported flags for `runcrate_job.py`: `--model-name`, `--reward {sparse,shaped}`, `--executor {docker,modal,subprocess}`, `--train-file`, `--output-dir`, `--max-steps`, `--max-completion-length`, `--learning-rate`, `--smoke-test`, `--dry-run`.

### Modal (Serverless L4/A100 + `modal.Sandbox`)

```bash
uv sync --extra modal
modal token new
modal run src/rlvr_lab/train/modal_app.py --reward sparse --smoke-test
```

Supported entrypoint args for `modal_app.py`: `--reward`, `--smoke-test` (defaults `True`), `--max-steps`, `--gpu` (default `L4`), `--train-file` (default `/data/train.jsonl`), `--output-dir` (default `/outputs/modal-grpo`).

> **Pre-launch note:** In `src/rlvr_lab/train/modal_app.py`, `TINY_AGENT_SANDBOX_PIP_SPEC` currently contains the placeholder `<org>` (`@v0.2.1`). Replace `<org>` with `amudgal47` before executing `modal run` against a remote cluster.

## Verified CPU Metrics & Reward-Hack Study

Re-verified locally against `HEAD` (`de08dd3`) and `tiny-agent-sandbox` `v0.2.1` (`ff8476e`):

- **Lint:** `uv run ruff check src/ tests/` → `All checks passed!` (0 errors)
- **Unit tests:** `uv run pytest tests/ -v` → `76 passed`
- **Dataset export:** `data/train.jsonl` (10 tasks: 4 sandbox + 6 variants), `data/eval.jsonl` (6 held-out tasks: 2 sandbox + 4 variants), zero `task_id` overlap
- **Held-out gold evaluation (`uv run rlvr eval --mode gold`):**
  - `pass_at_1 = 1.0`
  - `schema_validity_rate = 1.0`
  - `nonce_verified_rate = 1.0`
  - `mean_completion_chars = 416.33`
  - `zero_std_rate = 0.0` (single-completion mode; no grouped rollouts provided)
  - `reward_mean = 1.0`, `reward_std = 0.0`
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
│   ├── train.jsonl          # 10 tasks (4 tiny-agent-sandbox + 6 synthetic variants)
│   └── eval.jsonl           # 6 held-out tasks (2 tiny-agent-sandbox + 4 synthetic variants)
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
