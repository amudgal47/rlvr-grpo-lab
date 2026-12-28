# ADR-002: Pluggable Isolated Reward Executors

- **Status:** Accepted
- **Date:** 2026-12-26
- **Context Commit:** `de08dd3` (`v0.1.1`)
- **Primary Source:** `src/rlvr_lab/rewards/executor.py`

## Context

`rlvr-grpo-lab` must run across three distinct execution environments without duplicating reward logic or running untrusted model patches inside the trainer process:
1. Local CPU laptops (macOS M3 / Linux) without Docker or CUDA.
2. Dedicated GPU instances (Runcrate) with native Docker available.
3. Serverless GPUs (Modal L4/A100) without a Docker daemon.

Additionally, reward scoring must defend against unittest footer spoofing (`os._exit(0)` + fake `OK`), env-var nonce snooping, symlink/special-file escapes, binary fixture corruption, and malformed `task_id` values.

## Decision

Define a minimal `VerifierExecutor` protocol (`name`, `verify(...) -> VerifierResult`) with three interchangeable backends selected via `get_executor(kind)`:

1. **`HardenedSubprocessExecutor` (`subprocess`, CPU default):** Runs `agent_sandbox.verifier.grader_driver.py` out-of-process with scrubbed env (`GRADER_NONCE`, `GRADER_OUT`, `GRADER_WORKSPACE`, `GRADER_TESTS`, `GRADER_TIMEOUT`), best-effort POSIX `RLIMIT_CPU` and `RLIMIT_AS` (512 MB), fork-safe warning reporting (`rlimit_warnings.log` → `last_limit_warnings`), and `verify_grader_envelope`.
2. **`DockerSandboxExecutor` (`docker`):** Wraps `agent_sandbox.verifier.SeparateVerifier` using `_sanitize_task_id()`, `check_no_special_files(resolved_tests)`, and `shutil.copytree(..., symlinks=False)`.
3. **`ModalSandboxExecutor` (`modal`):** Runs `grader_driver.py` inside `modal.Sandbox.create(..., block_network=True)`, passing text and base64-encoded binary files plus `grader_driver_source` via **stdin JSON payload** (no CLI arg length overflow or host mount assumptions). Host snapshotting and the remote `_MODAL_BOOTSTRAP_SCRIPT` both reject path traversal and escapes.

All backends rely on `tiny-agent-sandbox` (`v0.2.1`, `ff8476e`), where `grader_driver.py` passes structured `unittest.TestResult` counts over an anonymous `os.pipe()` fd instead of `sys.argv[2]`.

## Consequences

- **Positive:**
  - Single reward implementation (`sparse_verifier_reward`, `shaped_verifier_reward`) works identically across laptop CPU, Runcrate Docker, and serverless Modal.
  - Binary files survive Modal Sandbox serialization intact, and macOS Darwin `RLIMIT_AS` refusals surface as explicit warnings instead of silent failures.
  - Reproduced `basket-repair` exploit drops from `1.0000` (`naive_unhardened_regex_reward`) to `0.0000` (`sparse_verifier_reward`) and `0.2000` (`shaped_verifier_reward`).
- **Negative / Tradeoffs:**
  - `HardenedSubprocessExecutor` is explicitly **not** an OS sandbox (no filesystem or network isolation); untrusted workloads must use `docker` or `modal`.
  - Single-UID container execution still permits same-UID in-process tampering inside the child test runner unless UID separation or an IPC verifier container is added.
  - `ModalSandboxExecutor` creates a fresh `modal.Sandbox` per verification call, adding latency relative to local subprocesses.
