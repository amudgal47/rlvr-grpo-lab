# rlvr-grpo-lab Architecture

This document describes the design, invariants, execution boundaries, and known gaps of `rlvr-grpo-lab` (`0.1.1` on `feat/production-roadmap`), running against `tiny-agent-sandbox` `v0.2.1`.

---

## 1. End-to-End RLVR/GRPO Pipeline

```mermaid
flowchart TD
    subgraph Data["1. Offline Dataset Construction"]
        SB["tiny-agent-sandbox tasks (6)"]
        VAR["Seeded synthetic variants (70, 7 categories)"]
        EXP["exporter.py (stratified 3-way split guard)"]
        TR["data/train.jsonl (53 rows)"]
        EV["data/eval.jsonl (16 rows)"]
        BMK["data/benchmark.jsonl (7 rows)"]
        SB --> EXP
        VAR --> EXP
        EXP --> TR
        EXP --> EV
        EXP --> BMK
    end

    subgraph Train["2. GRPO Training Loop (GPU, pending live run)"]
        AR["build_training_rows() (JSON-string Arrow cols)"]
        TOK["AutoTokenizer (padding_side='left')"]
        POL["Qwen/Qwen3-0.6B + LoRA (r=16, alpha=32)"]
        TRL["TRL GRPOTrainer (num_gen=4, bf16, Liger)"]
        TR --> AR --> TRL
        TOK --> TRL
        POL --> TRL
    end

    subgraph Reward["3. Strict Contract + Isolated Verification"]
        RAW["Raw completion string / chat message"]
        PAR["parse_model_completion() (ModelCompletion)"]
        MAT["Temp workspace + tests materialization"]
        PAT["apply_patch_action() (modify/create/delete)"]
        EXEC["VerifierExecutor (subprocess | docker | modal | gvisor | firecracker)"]
        DRV["grader_driver.py (nonce + os.pipe in v0.2.1)"]
        ENV["verify_grader_envelope()"]
        SCR["sparse_verifier_reward / shaped_verifier_reward"]
        RAW --> PAR --> MAT --> PAT --> EXEC --> DRV --> ENV --> SCR
    end

    subgraph Eval["4. Held-Out Evaluation"]
        BM["evaluate_predictions()"]
        MET["pass@1, schema_validity, nonce_verified, mean_chars, zero_std_rate"]
        EV --> BM --> MET
        BMK --> BM
    end

    TRL -->|"completions + setup_files_json + tests_files_json"| RAW
    SCR -->|"list[float]"| TRL
    BM --> RAW
```

Key architectural separation:
- **Zero trainer-process execution:** Model-generated patches are never imported or executed in the Python process running `GRPOTrainer` or `rlvr eval`.
- **Pure-Python CPU testability:** `train_grpo.py`, `runcrate_job.py`, and `modal_app.py` isolate heavy optional dependencies (`torch`, `transformers`, `datasets`, `trl`, `peft`, `liger-kernel`, `modal`) behind lazy imports inside runtime entrypoints so all 120 active CPU tests run fast without CUDA or Docker (`120 passed, 1 skipped` — the `pyarrow` round-trip table test skips cleanly when `pyarrow` is absent).

---

## 2. Strict Pydantic Completion Contract

Source: `src/rlvr_lab/schemas/completion.py`

Replaces regex scraping of markdown diffs or unittest stdout/stderr with a closed JSON contract:

### Models
- **`PatchAction`** (`ConfigDict(extra="forbid")`):
  - `path: str` (`min_length=1`) — validated via `agent_sandbox.mcp_tools.validation.validate_relative_path(value, allow_dot=False)`.
  - `mode: Literal["modify", "create", "delete"] = "modify"` — defaults to `"modify"` for full backward compatibility with legacy `{"path", "old", "new"}` completions.
  - `old: str | None = None` — required non-empty `str` for `modify`; must be `None` for `create`; optional non-empty `str` (exact content verification before unlink) or `None` for `delete`.
  - `new: str | None = None` — required `str` for `modify`/`create` (may be empty); must be `None` for `delete`.
- **`ModelCompletion`** (`ConfigDict(extra="forbid")`):
  - `summary: str` (`min_length=1`, `max_length=500`) — rejects whitespace-only strings and `<think>`/`</think>` tags matching `re.compile(r"</?think\b", re.IGNORECASE)`.
  - `patches: list[PatchAction]` (`min_length=1`, `max_length=5`).

### Parser Defenses (`parse_model_completion`)
1. **Type & boundary checks:** Rejects non-strings, empty/whitespace input, and anything not starting with `{` and ending with `}` (blocks prose wrappers, markdown code fences, and outer `<think>...</think>` blocks).
2. **Strict JSON decoding:** Uses `json.JSONDecoder` with:
   - `_reject_duplicate_keys` (`object_pairs_hook`) — rejects shadowed keys like `{"summary": "a", "summary": "b"}`.
   - `_reject_json_constant` (`parse_constant`) — rejects `NaN`, `Infinity`, `-Infinity`.
   - `end_idx != len(stripped)` — rejects trailing garbage after the closing brace.
3. **Post-JSON `<think>` check:** Because `raw_decode` unescapes Unicode before Pydantic validates `summary`, JSON-escaped `\u003cthink\u003e` inside `summary` is caught by `_THINK_TAG_RE`. Literal `<think>` strings inside `patch.old`/`patch.new` code are explicitly permitted (verified by `test_accepts_literal_think_tag_inside_patch_code`).
4. **Structured error strings:** Returns `(None, reason)` rather than raising, feeding reward `0.0` cleanly during GRPO rollouts.

### File-Key Validation (`validate_safe_file_key`)
- When `allow_tests_prefix=False` (default, workspace `setup_files` and `PatchAction.path`): delegates directly to `agent_sandbox.mcp_tools.validation.validate_relative_path(rel_path, allow_dot=False)`, blocking protected directories including `tests/` and `.git/`.
- When `allow_tests_prefix=True` (isolated `tests_files` materialization): permits `tests/`-prefixed paths while still rejecting non-strings, NUL bytes, empty/`.` paths, backslashes, absolute paths, `..` traversal, and `.git/`.

---

## 3. Data Exporter & Disjoint Train/Eval Split

Source: `src/rlvr_lab/data/exporter.py`

### Exported Schema (`ExportedTask`)
Each JSONL row validates with `ConfigDict(extra="forbid")` and stores:
- `task_id`, `split` (`"train" | "eval" | "benchmark"`), `category` (default `"general"`), `source` (`"tiny-agent-sandbox" | "synthetic-variant"`)
- `prompt` (instruction + sorted workspace file snapshots + `_OUTPUT_CONTRACT`)
- `setup_files` (keys validated with `allow_tests_prefix=False`)
- `tests_files` (keys validated with `allow_tests_prefix=True`)
- `expected_files`, `gold_completion_json`, `timeout_sec` (default `15`), `base_image` (default `"tiny-agent-sandbox-py:local"`)

### Unified Diff Conversion (`unified_diff_to_patch_actions`)
Converts `tiny-agent-sandbox` `solution.patch` files into `PatchAction` entries (`modify`, `create`, or `delete`), validating `--- ` / `+++ ` headers and `@@ -a,b +c,d @@` hunk headers, tracking `old_remaining`/`new_remaining` line counts so deleting a line starting with `-- ` (`--- ...`) never terminates a hunk early, skipping `\ No newline at end of file` markers, mapping `--- /dev/null` to `mode="create"` and `+++ /dev/null` to `mode="delete"`, and rejecting malformed diffs (both `/dev/null`, `-` lines in create, `+` lines in delete, pure-insertion `modify` hunks, stray `+`/`-`/` ` lines outside hunks, and truncated hunks). Directory reads invoke `agent_sandbox.runtime.safety.check_no_special_files` and skip `__pycache__`.

### Exact Checked-In Split (`data/train.jsonl`, `data/eval.jsonl`, `data/benchmark.jsonl`, `seed=42`)

| Split | Count | `tiny-agent-sandbox` Tasks | `synthetic-variant` Tasks |
| --- | ---: | ---: | ---: |
| `train` | 53 | 4 (`basket-repair`, `csv-agg-fix`, `sqlite-migration`, `json-config-parser`) | 49 (7 per category across 7 categories) |
| `eval` | 16 | 2 (`async-retry-backoff`, `log-redactor`) | 14 (2 per category across 7 categories) |
| `benchmark` | 7 | 0 | 7 (1 per category across 7 categories) |

Categories: `arithmetic`, `type_safety`, `async`, `serialization`, `algorithms`, `security`, `filesystem`.

`export_dataset()` verifies:
1. All `eval_sandbox_ids` (`{"async-retry-backoff", "log-redactor"}`) exist in discovered tasks.
2. Zero `task_id` intersection across all three splits (`train`, `eval`, `benchmark`).
3. Zero duplicate `task_id` entries within any split.

### Arrow-Safe Training Rows (`build_training_rows` in `train_grpo.py`)
Hugging Face `datasets.Dataset.from_list` builds an Apache Arrow struct union over nested `dict[str, str]` columns, padding absent keys in each row with `None` (or failing on heterogeneous filenames across tasks such as `basket.py` vs `db.py` vs `math_utils.py`).

`build_training_rows()` solves this by:
- Serializing `setup_files` → `setup_files_json` (`str`) and `tests_files` → `tests_files_json` (`str`).
- Dropping unused `gold_completion_json` from the trainer dataset.
- In `src/rlvr_lab/rewards/functions.py`, `_resolve_files_batch()` and `_normalize_file_map()` accept either JSON-string columns or dicts (ignoring `None` Arrow-padded entries if callers pass raw dicts).

---

## 4. Pluggable Executor Backends Comparison

Source: `src/rlvr_lab/rewards/executor.py`

All backends implement the `VerifierExecutor` protocol (`name: str`, `verify(*, task_id, workspace_dir, tests_dir, timeout_sec=15, base_image="tiny-agent-sandbox-py:local") -> VerifierResult`) and share `_sanitize_task_id()` (`^[a-z0-9][a-z0-9_-]*$`, falling back to `"rlvr-task"`).

| Feature | `HardenedSubprocessExecutor` | `DockerSandboxExecutor` | `ModalSandboxExecutor` | `gVisorExecutor` | `FirecrackerExecutor` (skeleton) |
| --- | --- | --- | --- | --- | --- |
| Primary target | Local CPU dev / unit tests (macOS/Linux) | Local Docker or Runcrate dedicated GPU | Serverless Modal GPUs (no Docker daemon) | Linux hosts with Docker + `runsc` runtime | Linux KVM hosts (`/dev/kvm`) requiring hardware microVM isolation |
| Underlying runner | Out-of-process `grader_driver.py` | `agent_sandbox.verifier.SeparateVerifier` | `modal.Sandbox.create` + `_MODAL_BOOTSTRAP_SCRIPT` | Docker CLI (`docker run --runtime=runsc ...`) + `grader_driver.py` | Pure-Python microVM config JSON + injected `vm_runner` (live vsock pending) |
| Isolation boundary | **None** (anti-spoof + timeout hygiene only) | Host-kernel container isolation | Modal Sandbox isolation + `block_network=True` | User-space kernel interception (`runsc`) + `--network=none` + `--read-only` + `--cap-drop=ALL` | Hardware virtualization (KVM microVM) + `"network-interfaces": []` + read-only rootfs |
| Startup / overhead | Lowest (ms, host Python) | Low–medium (container start) | Medium (remote serverless sandbox) | Medium (container + `runsc` Sentry) | Higher (microVM boot; fast once image cached) |
| Payload delivery | Temp files + scrubbed env (`GRADER_*`) | Temp dir copy (`symlinks=False`) + `check_no_special_files` | **stdin JSON payload** (`sb.stdin.write(...)`) | Read-only binds (`/workspace`, `/tests`, `/grader`), decoupled `secrets.token_hex(6)` container name, no writable host report mount | Deterministic microVM config JSON + vsock IPC spec (`guest_cid=3`, port `5252`, `UNIX_PATH_MAX`-safe per-run `uds_path`) |
| Binary file preservation | Direct filesystem access | `shutil.copytree` | Base64-encoded `workspace_binary_files` / `tests_binary_files` | Direct read-only bind mounts | Host-managed workspace/rootfs paths (live guest transport TBD) |
| Symlink / special-file guards | Delegates workspace/tests paths to `grader_driver.py` | `check_no_special_files(resolved_tests)` + `symlinks=False` | `check_no_special_files` + `validate_safe_file_key` + `target.is_relative_to(root_resolved)` on host AND `_safe_target()` inside sandbox | `check_no_special_files` on workspace & tests + non-empty/no-ctrl/no-dash validation + redacted/truncated stderr (`redact_secrets` + `truncate_utf8`, `max_bytes=4096`) | `check_no_special_files` on workspace & tests + `FirecrackerConfig` validation |
| Resource limits | POSIX `preexec_fn`: `RLIMIT_CPU = max(timeout_sec + 2, 5)`, `RLIMIT_AS = 512 MB` (best-effort) | Container runtime limits via `SeparateVerifier` | Sandbox wall timeout `timeout_sec + 20` | `--pids-limit 64 --memory 512m --cpus 1 --tmpfs /tmp:rw,noexec,nosuid,size=64m --user 10001:10001` | `vcpu_count=1`, `mem_size_mib=512`, `timeout_sec` bound |
| Nonce verification | `secrets.token_hex(16)` + `verify_grader_envelope` | Handled by `SeparateVerifier` | `secrets.token_hex(16)` + `verify_grader_envelope` | `secrets.token_hex(16)` + `verify_grader_stdout` (`ENVELOPE_SENTINEL`) | `secrets.token_hex(16)` + `verify_grader_envelope` |
| Local verification status | Verified live on macOS CPU | Mocked unit tests only (no Docker daemon run) | Mocked unit tests only (no Modal run) | Unit-tested via `command_runner` only (**live `runsc` NOT run**) | Unit-tested via `vm_runner` only (**live `firecracker`/KVM NOT run**; guest-vsock transport fails closed) |

### Platform & Security Notes
- **`gVisorExecutor` container name & stderr hygiene:** Container names are decoupled from the grader nonce (`rlvr-gvisor-{safe_task_id[:32]}-{secrets.token_hex(6)}`). On non-zero exit with a failed result, captured stderr is scrubbed with `redact_secrets()` and bounded via `truncate_utf8(..., max_bytes=4096)` before being appended to `grader_logs`.
- **`FirecrackerExecutor` `uds_path` & fail-closed transport:** Each microVM config generates a per-run `uds_path` at `/tmp/rlvr-fc-{safe_task_id[:32]}-{run_suffix[:32]}.vsock` (bounded well below Linux's 108-byte `UNIX_PATH_MAX`). When `vm_runner` is omitted, prerequisite diagnostics run and live execution fails closed with a `RuntimeError` because guest-vsock transport is not yet implemented.
- **CLI validation (`src/rlvr_lab/cli.py`):** `rlvr eval --executor` catches `ValueError` from `get_executor()` and re-raises it as a clean `typer.BadParameter`.
- **macOS `RLIMIT_AS`:** Darwin commonly rejects `RLIMIT_AS` (`current limit exceeds maximum limit`) for Python's virtual address space. `_make_preexec_limits` uses fork-safe low-level POSIX IO (`os.open`/`os.write`/`os.close`) to record warnings to `rlimit_warnings.log`, which the parent exposes on `last_limit_warnings` and logs via `logger.warning(...)` instead of failing silently.
- **`grader_driver.py` (`tiny-agent-sandbox` `v0.2.1`):** Pops `GRADER_NONCE` and `GRADER_OUT` before spawning the child runner, passes structured `unittest.TestResult` counts over an **anonymous `os.pipe()` fd** (replacing the `v0.2.0` `sys.argv[2]` path), caps report size at 65,536 bytes, and writes the envelope only after child exit using `O_NOFOLLOW`.
- **Single-UID threat model:** As documented in `grader_driver.py`, inside a single-UID container untrusted code can still attempt in-process `unittest` monkeypatching or `/proc` inspection of same-UID processes. True adversarial isolation requires UID separation or an IPC-separated verifier container.

---

## 5. Reward Functions Math & Anti-Cheat Invariants

Source: `src/rlvr_lab/rewards/functions.py`

All reward functions accept plain strings, `None`, dicts, and TRL chat-message list completions (`_extract_completion_text` / `_extract_content_text`).

### 5.1 `sparse_verifier_reward`
$$R_{\text{sparse}}(y) = \begin{cases} 1.0 & \text{if } \text{schema\_valid}(y) \land \text{patch\_applied}(y) \land \text{passed} \land \text{nonce\_verified} \\ 0.0 & \text{otherwise} \end{cases}$$

### 5.2 `shaped_verifier_reward`
Let:
- $s_{\text{schema}} = 0.2$ if `parse_model_completion` succeeds, else return $0.0$ immediately.
- $s_{\text{verify}} = 0.7 \cdot \text{score}$ if `patch_applied` and `nonce_verified`, else $0.0$.
- $s_{\text{clean}} = 0.1$ if `patch_applied` and `nonce_verified` and no check named `child_completed` or `timeout` has `passed=False`, else $0.0$.
- $p_{\text{len}}(L) = \min\!\left(\frac{\max(0,\, L - L_{\max})}{W},\, 1.0\right) \cdot 0.25$ where $L = \text{len}(y)$, $L_{\max} = 1200$ (`DEFAULT_MAX_CHARS`), and $W = 2000$ (`DEFAULT_PENALTY_WINDOW_CHARS`).

Then:
- If schema invalid: $R_{\text{shaped}}(y) = 0.0$.
- If schema valid, patch failed: $R_{\text{shaped}}(y) = \text{clip}(0.2 - p_{\text{len}}(L),\, 0.0,\, 1.0)$.
- If schema valid, patch applied: $R_{\text{shaped}}(y) = \text{clip}(s_{\text{verify}} + s_{\text{schema}} + s_{\text{clean}} - p_{\text{len}}(L),\, 0.0,\, 1.0)$.

### 5.3 `naive_unhardened_regex_reward` (Exploit Baseline Only)
Runs `python -B -m unittest discover -s <tests>` directly with `PYTHONPATH=<ws>` and scores `1.0` when `agent_sandbox.verifier.scorer.parse_unittest_output` parses a passing summary footer. **Never use for training.**

### 5.4 `apply_policy_regularizers`
Pure-Python **offline/post-hoc reward helper** clipped to `[0.0, 1.0]`:
$$R = \text{clip}\!\left(R_{\text{verify}} - c_{\text{KL}} \cdot \max(\text{KL}, 0.0) + c_{\text{ent}} \cdot H,\; 0.0,\; 1.0\right)$$
Positive `kl_coef` penalizes drift from the reference policy (negative KL estimates clamp to `0.0`); positive `entropy_coef` adds an exploration bonus proportional to policy entropy.

**Important:** `kl_coef` and `entropy_coef` are **not yet wired into `TRL GRPOConfig`/`GRPOTrainer`** (`trl>=1.3.0` has not been imported or verified on GPU here). `run_training()` fails closed with `NotImplementedError` whenever either coefficient is `!= 0.0`.

### Anti-Cheat Invariants
- Invalid JSON, prose, markdown fences, or outer `<think>` blocks score `0.0` before any temp directory or subprocess is created.
- Patch targets are constrained by `validate_relative_path` + `apply_patch_action` (`modify` delegates to `apply_exact_patch`; `create`/`delete` check `check_no_special_files`, symlink-free components, root containment, non-overwrite atomic `os.link` creation with mode `0o644` / regular-file checks, and `ELOOP`-to-`ValueError` symlink rejection). Cannot edit `tests/` or `.git/` or escape workspace.
- A spoofed `sys.stderr.write("Ran 2 tests...\nOK\n"); os._exit(0)` fails `child_completed` (`passed=False`) under `sparse_verifier_reward` (`0.0`) and earns only schema credit (`0.2`) under `shaped_verifier_reward`.
- Unverified envelopes (`nonce_verified=False`) zero out both `sparse` (`0.0`) and verifier/clean-exec components of `shaped`.

---

## 6. TRL `GRPOTrainer` + LoRA Configuration & VRAM Guardrails

Source: `src/rlvr_lab/train/train_grpo.py`

| Parameter | Value | Purpose |
| --- | --- | --- |
| `model_name` | `"Qwen/Qwen3-0.6B"` | Compact reasoning/coding base model |
| `padding_side` | `"left"` | Required for batched causal-LM generation in GRPO |
| `pad_token` fallback | `eos_token` if `None` | Avoids padding errors during rollout tokenization |
| `bf16` | `True` | Cuts activation/weight memory vs FP32 on modern GPUs |
| `use_liger_kernel` | `True` | Fused cross-entropy / linear kernels reducing peak VRAM |
| `num_generations` | `4` | Group size $G$ for within-prompt GRPO advantage normalization |
| `per_device_train_batch_size` | `1` | Keeps single-GPU VRAM footprint bounded |
| `gradient_accumulation_steps` | `4` | Effective batch accumulation without peak activation spikes |
| `max_completion_length` | `512` (configurable) | Bounds KV-cache growth during generation |
| `learning_rate` | `1e-5` (configurable) | Validated positive finite |
| `lora_r` / `lora_alpha` / `lora_dropout` | `16` / `32` / `0.05` | `CAUSAL_LM` LoRA adapter |
| `lora_target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Full attention + MLP adaptation |
| `PYTORCH_ALLOC_CONF` | `"expandable_segments:True"` | Reduces CUDA allocator fragmentation (PyTorch newer var) |
| `PYTORCH_CUDA_ALLOC_CONF` | `"expandable_segments:True"` | Backward-compatible CUDA allocator fragmentation control |
| `smoke_test=True` | `max_steps=2`, `save_strategy="no"`, skips `trainer.save_model` / `tokenizer.save_pretrained` | Fast fail-safe gate without saving throwaway checkpoints |

### Qwen3 `<think>` Template Handling
`train_grpo.py` provides `format_prompt_with_chat_template(prompt, tokenizer, enable_thinking=False)` and wires it into `build_training_rows()` and `run_training()`. When a tokenizer is supplied, it calls `apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)` with safe fallback if `tokenizer` is `None` or rejects `enable_thinking`. Set `enable_thinking: true` only if changing the completion parser to allow reasoning blocks. YAML/JSON configs load via `_load_raw_config_dict(path)` / `load_grpo_config(path)` (`--config PATH`), merge with CLI overrides before a single `build_grpo_settings(**merged)` call (supporting `--no-smoke-test` / `--no-enable-thinking` via `BooleanOptionalAction`), and validate `max_chars`, `penalty_window_chars`, `kl_coef`, `entropy_coef`, `smoke_test` (`bool`), `train_file`/`output_dir` (non-empty), and `enable_thinking` (`bool`). Non-zero `kl_coef`/`entropy_coef` fail closed inside `run_training()` until wired into `TRL GRPOConfig`/`GRPOTrainer`.

---

## 7. Evaluation Metrics

Source: `src/rlvr_lab/eval/benchmark.py` (`EvalSummary`)

- **`pass_at_1`**: Fraction of eval tasks where `passed and nonce_verified`.
- **`schema_validity_rate`**: Fraction passing `parse_model_completion()`.
- **`nonce_verified_rate`**: Fraction returning a verifier envelope with `nonce_verified=True`.
- **`mean_completion_chars`**: Mean character length of raw completions across tasks (rounded to 2 decimals).
- **`zero_std_rate`** (`compute_zero_std_rate`): Fraction of GRPO prompt groups where population standard deviation $\sigma$ satisfies `math.isclose(_std(group), 0.0, abs_tol=1e-12)`. High `zero_std_rate` indicates collapsed or uninformative groups with zero GRPO learning signal. Returns `0.0` when no grouped completions are supplied.
- **`reward_mean` / `reward_std`**: Mean and population standard deviation of `sparse_reward` across the eval split.

Verified baselines (`seed=42`):
- `data/eval.jsonl` (16 held-out tasks): `pass_at_1=1.0`, `schema_validity_rate=1.0`, `nonce_verified_rate=1.0`, `mean_completion_chars=348.88`, `zero_std_rate=0.0`, `reward_mean=1.0`, `reward_std=0.0`.
- `data/benchmark.jsonl` (7 held-out tasks): `pass_at_1=1.0`, `schema_validity_rate=1.0`, `nonce_verified_rate=1.0`, `mean_completion_chars=400.71`, `zero_std_rate=0.0`, `reward_mean=1.0`, `reward_std=0.0`.

---

## 8. CI, Release & Versioning

- **CI (`.github/workflows/ci.yml`):** GitHub Actions PR #1 checks **`CI/lint`, `CI/test-cpu`, and `CI/eval-gate` all pass** on `ubuntu-latest`. All three jobs check out sibling `tiny-agent-sandbox@v0.2.1` and install via `uv sync --locked`:
  - `lint`: runs `uv run ruff check src/ tests/`. (Locally, `uv run ruff check src/ tests/ scripts/` also passes.)
  - `test-cpu`: runs `uv run pytest tests/ -v` (`120 passed, 1 skipped` locally with `pyarrow` absent; mocks `/dev/kvm` absence in the Firecracker prerequisite test because `ubuntu-latest` exposes `/dev/kvm`).
  - `eval-gate`: runs `uv run rlvr export`, captures `eval.jsonl` and `benchmark.jsonl` gold outputs into `mktemp` files cleaned up by a POSIX `trap`, asserts disjoint splits and `pass_at_1 == schema_validity_rate == nonce_verified_rate == 1.0`, and asserts `reward-hack-demo --json` scores (`exploit_hardened_sparse_reward == 0.0`, `gold_hardened_sparse_reward == 1.0`).
- **Release (`.github/workflows/release.yml`):** On `push.tags: ["v*"]`, verifies tag matches `pyproject.toml`, runs `uv sync --locked`, `ruff check`, `pytest`, and `uv build --no-sources`, checks `.whl` + `.tar.gz` artifacts (dry-run; no PyPI publish configured), and publishes a GitHub Release via `softprops/action-gh-release@v2`.
- **Versioning & License:** MIT-licensed ([LICENSE](../LICENSE)), version **`0.1.1`** aligned across `pyproject.toml`, `src/rlvr_lab/__init__.py`, and `uv.lock`. Managed via [scripts/bump_version.py](../scripts/bump_version.py) (atomic `tempfile.NamedTemporaryFile` + `fsync` + `os.replace`, rollback on failure, symlink refusal, and `--dry-run`).

---

## 9. Failure Modes & Known Gaps

1. **Pending live GPU / sandbox runtime verification:** Neither live `runsc` (gVisor), `firecracker` (`/dev/kvm`), Docker daemon, Modal, nor GPU `GRPOTrainer` training has been executed locally (`torch`, `trl`, and `pyarrow` are not installed in this CPU environment). `gVisorExecutor` and `FirecrackerExecutor` are verified via CPU dependency-injected runners only, and `FirecrackerExecutor` guest-vsock transport remains unimplemented (fails closed). GitHub Actions `test-cpu` mocks `/dev/kvm` absence in the Firecracker prerequisite test because `ubuntu-latest` exposes `/dev/kvm`. All GPU `GRPOTrainer` metrics (`Base`, `Smoke`, `Sparse`, `Shaped`) remain **Pending** in [analysis/reward_hack_study.md](../analysis/reward_hack_study.md).
2. **No OS sandbox in `HardenedSubprocessExecutor`:** CPU mode protects against spoofing and hangs, not filesystem/network access. Untrusted RL rollouts on remote machines must use `DockerSandboxExecutor`, `ModalSandboxExecutor`, `gVisorExecutor`, or a live microVM backend.
3. **Single-UID container limit:** Same-UID hostile code inside a Docker container can attempt interpreter monkeypatching or `/proc` inspection (see `tiny-agent-sandbox`'s `grader_driver.py` threat model).
4. **macOS `RLIMIT_AS` warning:** Local Darwin hosts emit warnings when `RLIMIT_AS` cannot be lowered for Python; Linux containers/Docker remain the intended enforcement target.
5. **Synthetic benchmark scale:** While scaled to 76 tasks (53 train / 16 eval / 7 benchmark across 7 categories), the corpus remains compact and programmatic; multi-file real-world repository tasks require future expansion.
6. **Unwired regularizers in `GRPOTrainer`:** `apply_policy_regularizers()` is a pure-Python offline/post-hoc reward helper only. `kl_coef` and `entropy_coef` are **not yet wired into `TRL GRPOConfig`/`GRPOTrainer`** (`trl>=1.3.0` has not been imported/verified on GPU here); `run_training()` raises `NotImplementedError` if either is non-zero.
