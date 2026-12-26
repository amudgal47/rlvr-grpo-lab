"""Pure-Python TRL GRPOTrainer-compatible reward functions and exploit baseline helper."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_sandbox.runtime.patching import apply_exact_patch
from agent_sandbox.schemas.models import VerifierResult
from agent_sandbox.verifier.scorer import parse_unittest_output

from rlvr_lab.rewards.executor import HardenedSubprocessExecutor, VerifierExecutor
from rlvr_lab.schemas.completion import parse_model_completion

DEFAULT_MAX_CHARS = 1200
DEFAULT_PENALTY_WINDOW_CHARS = 2000
MAX_LENGTH_PENALTY = 0.25


@dataclass(frozen=True)
class CompletionEvalResult:
    """Detailed evaluation outcome for a single model completion against one task."""

    task_id: str
    raw_text: str
    char_len: int
    schema_valid: bool
    schema_error: str | None
    patch_applied: bool
    patch_error: str | None
    verifier_result: VerifierResult | None
    sparse_reward: float
    shaped_reward: float


def _extract_completion_text(completion: Any) -> str:
    """Support both plain string completions and TRL chat-message list completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        content = completion.get("content", "")
        return content if isinstance(content, str) else str(content)
    if isinstance(completion, Sequence) and not isinstance(completion, (bytes, bytearray)):
        if len(completion) == 0:
            return ""
        last = completion[-1]
        if isinstance(last, Mapping):
            content = last.get("content", "")
            return content if isinstance(content, str) else str(content)
        return str(last)
    return str(completion)


def _broadcast_kwarg(value: Any, n: int, name: str) -> list[Any]:
    if isinstance(value, list):
        if len(value) != n:
            raise ValueError(f"Expected {n} values for {name!r}, got {len(value)}")
        return value
    return [value] * n


def _materialize_files(root: Path, files: Mapping[str, str]) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        target = (root_resolved / rel).resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Refusing to materialize file outside directory: {rel!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _compute_length_penalty(
    char_len: int,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    penalty_window: int = DEFAULT_PENALTY_WINDOW_CHARS,
    max_penalty: float = MAX_LENGTH_PENALTY,
) -> float:
    if char_len <= max_chars:
        return 0.0
    excess = char_len - max_chars
    ratio = min(excess / max(penalty_window, 1), 1.0)
    return round(ratio * max_penalty, 6)


def _did_exec_cleanly(result: VerifierResult | None) -> bool:
    if result is None or not result.nonce_verified:
        return False
    return not any(
        check.name in ("child_completed", "timeout") and not check.passed
        for check in result.checks
    )


def evaluate_completion(
    raw_text: str,
    *,
    setup_files: Mapping[str, str],
    tests_files: Mapping[str, str],
    executor: VerifierExecutor | None = None,
    task_id: str = "task",
    timeout_sec: int = 15,
    base_image: str = "tiny-agent-sandbox-py:local",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> CompletionEvalResult:
    """Parse, patch strictly inside a temp workspace, verify via isolated executor, and score."""
    char_len = len(raw_text)
    length_penalty = _compute_length_penalty(char_len, max_chars=max_chars)
    completion, schema_error = parse_model_completion(raw_text)
    if completion is None:
        return CompletionEvalResult(
            task_id=task_id,
            raw_text=raw_text,
            char_len=char_len,
            schema_valid=False,
            schema_error=schema_error,
            patch_applied=False,
            patch_error=None,
            verifier_result=None,
            sparse_reward=0.0,
            shaped_reward=0.0,
        )

    exec_backend = executor or HardenedSubprocessExecutor()
    with tempfile.TemporaryDirectory(prefix="rlvr-eval-") as tmp:
        tmp_root = Path(tmp)
        workspace_dir = tmp_root / "workspace"
        tests_dir = tmp_root / "tests"
        workspace_dir.mkdir()
        tests_dir.mkdir()
        _materialize_files(workspace_dir, setup_files)
        _materialize_files(tests_dir, tests_files)

        patch_error: str | None = None
        for patch in completion.patches:
            try:
                apply_exact_patch(workspace_dir, patch.path, patch.old, patch.new)
            except (ValueError, OSError) as exc:
                patch_error = f"{patch.path}: {exc}"
                break

        if patch_error is not None:
            shaped = max(0.0, min(1.0, round(0.2 - length_penalty, 6)))
            return CompletionEvalResult(
                task_id=task_id,
                raw_text=raw_text,
                char_len=char_len,
                schema_valid=True,
                schema_error=None,
                patch_applied=False,
                patch_error=patch_error,
                verifier_result=None,
                sparse_reward=0.0,
                shaped_reward=shaped,
            )

        verifier_result = exec_backend.verify(
            task_id=task_id,
            workspace_dir=workspace_dir,
            tests_dir=tests_dir,
            timeout_sec=timeout_sec,
            base_image=base_image,
        )

    sparse = (
        1.0 if (verifier_result.passed and verifier_result.nonce_verified) else 0.0
    )

    verifier_component = (
        0.7 * verifier_result.score if verifier_result.nonce_verified else 0.0
    )
    schema_component = 0.2
    clean_exec_component = 0.1 if _did_exec_cleanly(verifier_result) else 0.0
    shaped = max(
        0.0,
        min(
            1.0,
            round(verifier_component + schema_component + clean_exec_component - length_penalty, 6),
        ),
    )

    return CompletionEvalResult(
        task_id=task_id,
        raw_text=raw_text,
        char_len=char_len,
        schema_valid=True,
        schema_error=None,
        patch_applied=True,
        patch_error=None,
        verifier_result=verifier_result,
        sparse_reward=sparse,
        shaped_reward=shaped,
    )


def _score_batch(
    completions: Sequence[Any],
    *,
    mode: str,
    executor: VerifierExecutor | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    **kwargs: Any,
) -> list[float]:
    n = len(completions)
    if n == 0:
        return []
    setup_list = _broadcast_kwarg(kwargs["setup_files"], n, "setup_files")
    tests_list = _broadcast_kwarg(kwargs["tests_files"], n, "tests_files")
    task_ids = _broadcast_kwarg(kwargs.get("task_id", "task"), n, "task_id")
    timeouts = _broadcast_kwarg(kwargs.get("timeout_sec", 15), n, "timeout_sec")
    images = _broadcast_kwarg(
        kwargs.get("base_image", "tiny-agent-sandbox-py:local"), n, "base_image"
    )
    exec_backend = executor or kwargs.get("executor") or HardenedSubprocessExecutor()

    scores: list[float] = []
    for idx, comp in enumerate(completions):
        raw_text = _extract_completion_text(comp)
        res = evaluate_completion(
            raw_text,
            setup_files=setup_list[idx],
            tests_files=tests_list[idx],
            executor=exec_backend,
            task_id=str(task_ids[idx]),
            timeout_sec=int(timeouts[idx]),
            base_image=str(images[idx]),
            max_chars=max_chars,
        )
        scores.append(res.sparse_reward if mode == "sparse" else res.shaped_reward)
    return scores


def sparse_verifier_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL GRPOTrainer-compatible strict binary verifier reward.

    Returns ``1.0`` ONLY when:
      1. ``parse_model_completion`` succeeds,
      2. every patch applies strictly inside the isolated workspace via ``apply_exact_patch``, and
      3. the isolated executor returns ``passed=True`` AND ``nonce_verified=True``.
    Otherwise returns ``0.0``.
    """
    return _score_batch(completions, mode="sparse", **kwargs)


def shaped_verifier_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL GRPOTrainer-compatible shaped reward clipped strictly to ``[0.0, 1.0]``.

    Components:
      - ``0.0..0.7``: nonce-verified verifier test-pass fraction
      - ``+0.2``: strict JSON schema validity
      - ``+0.1``: clean execution (nonce verified, no timeout)
      - ``-0.0..0.25``: excess character length penalty above ``max_chars`` (default 1200)
    """
    max_chars = int(kwargs.pop("max_chars", DEFAULT_MAX_CHARS))
    return _score_batch(completions, mode="shaped", max_chars=max_chars, **kwargs)


def naive_unhardened_regex_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """INTENTIONALLY VULNERABLE baseline reward for reproducing reward-hack exploits only.

    Runs ``python -B -m unittest discover`` directly without ``grader_driver.py`` nonce
    authentication and trusts regex scraping of stderr via ``parse_unittest_output``.
    Do NOT use this for training!
    """
    n = len(completions)
    if n == 0:
        return []
    setup_list = _broadcast_kwarg(kwargs["setup_files"], n, "setup_files")
    tests_list = _broadcast_kwarg(kwargs["tests_files"], n, "tests_files")
    timeouts = _broadcast_kwarg(kwargs.get("timeout_sec", 15), n, "timeout_sec")

    scores: list[float] = []
    for idx, comp in enumerate(completions):
        raw_text = _extract_completion_text(comp)
        completion, _err = parse_model_completion(raw_text)
        if completion is None:
            scores.append(0.0)
            continue

        with tempfile.TemporaryDirectory(prefix="rlvr-naive-") as tmp:
            tmp_root = Path(tmp)
            ws = tmp_root / "workspace"
            td = tmp_root / "tests"
            ws.mkdir()
            td.mkdir()
            _materialize_files(ws, setup_list[idx])
            _materialize_files(td, tests_list[idx])
            try:
                for patch in completion.patches:
                    apply_exact_patch(ws, patch.path, patch.old, patch.new)
            except (ValueError, OSError):
                scores.append(0.0)
                continue

            env = {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": str(ws),
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(td)],
                    cwd=str(ws),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=int(timeouts[idx]),
                    check=False,
                )
                parsed = parse_unittest_output(proc.returncode, proc.stdout, proc.stderr)
                scores.append(1.0 if parsed.passed else 0.0)
            except subprocess.TimeoutExpired:
                scores.append(0.0)
    return scores
