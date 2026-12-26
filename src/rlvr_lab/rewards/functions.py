"""Pure-Python TRL GRPOTrainer-compatible reward functions and exploit baseline helper."""

from __future__ import annotations

import json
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
from rlvr_lab.schemas.completion import parse_model_completion, validate_safe_file_key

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


def _extract_content_text(content: Any) -> str:
    """Normalize plain-string or multimodal chat content lists to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                text_val = block.get("text")
                if text_val is not None:
                    parts.append(text_val if isinstance(text_val, str) else str(text_val))
        return "".join(parts)
    return str(content)


def _extract_completion_text(completion: Any) -> str:
    """Support plain strings, ``None``, dicts, and TRL chat-message list completions."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        return _extract_content_text(completion.get("content"))
    if isinstance(completion, Sequence) and not isinstance(completion, (bytes, bytearray)):
        if len(completion) == 0:
            return ""
        last = completion[-1]
        if isinstance(last, Mapping):
            return _extract_content_text(last.get("content"))
        return "" if last is None else str(last)
    return str(completion)


def _broadcast_kwarg(value: Any, n: int, name: str) -> list[Any]:
    if isinstance(value, list):
        if len(value) != n:
            raise ValueError(f"Expected {n} values for {name!r}, got {len(value)}")
        return value
    return [value] * n


def _normalize_file_map(value: Any, *, field_name: str) -> dict[str, str]:
    """Accept a dict (ignoring ``None`` Arrow-padded entries) or JSON-object string."""
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object string for {field_name!r}")
        raw_map: Mapping[Any, Any] = parsed
    elif isinstance(value, Mapping):
        raw_map = value
    else:
        raise ValueError(f"Expected mapping or JSON string for {field_name!r}, got {type(value)}")
    cleaned: dict[str, str] = {}
    for k, v in raw_map.items():
        if v is None:
            continue
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"{field_name!r} entries must map str -> str")
        cleaned[k] = v
    return cleaned


def _resolve_files_batch(
    kwargs: Mapping[str, Any],
    *,
    dict_key: str,
    json_key: str,
    n: int,
) -> list[dict[str, str]]:
    if dict_key in kwargs and kwargs[dict_key] is not None:
        raw_list = _broadcast_kwarg(kwargs[dict_key], n, dict_key)
        return [_normalize_file_map(entry, field_name=dict_key) for entry in raw_list]
    if json_key in kwargs and kwargs[json_key] is not None:
        raw_list = _broadcast_kwarg(kwargs[json_key], n, json_key)
        return [_normalize_file_map(entry, field_name=json_key) for entry in raw_list]
    raise KeyError(f"Missing required reward kwarg {dict_key!r} or {json_key!r}")


def _materialize_files(
    root: Path,
    files: Mapping[str, str | None],
    *,
    allow_tests_prefix: bool = False,
) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        if content is None:
            continue
        norm = validate_safe_file_key(rel, allow_tests_prefix=allow_tests_prefix)
        target = (root_resolved / norm).resolve()
        if not target.is_relative_to(root_resolved) or target == root_resolved:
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
    raw_text: str | None,
    *,
    setup_files: Mapping[str, str | None],
    tests_files: Mapping[str, str | None],
    executor: VerifierExecutor | None = None,
    task_id: str = "task",
    timeout_sec: int = 15,
    base_image: str = "tiny-agent-sandbox-py:local",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> CompletionEvalResult:
    """Parse, patch strictly inside a temp workspace, verify via isolated executor, and score."""
    is_str = isinstance(raw_text, str)
    char_len = len(raw_text) if is_str else 0
    raw_text_display = raw_text if is_str else ""
    length_penalty = _compute_length_penalty(char_len, max_chars=max_chars)
    completion, schema_error = parse_model_completion(raw_text)  # type: ignore[arg-type]
    if completion is None:
        return CompletionEvalResult(
            task_id=task_id,
            raw_text=raw_text_display,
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
        _materialize_files(workspace_dir, setup_files, allow_tests_prefix=False)
        _materialize_files(tests_dir, tests_files, allow_tests_prefix=True)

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
                raw_text=raw_text_display,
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
        raw_text=raw_text_display,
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
    setup_list = _resolve_files_batch(
        kwargs, dict_key="setup_files", json_key="setup_files_json", n=n
    )
    tests_list = _resolve_files_batch(
        kwargs, dict_key="tests_files", json_key="tests_files_json", n=n
    )
    task_ids = _broadcast_kwarg(kwargs.get("task_id", "task"), n, "task_id")
    timeouts = _broadcast_kwarg(kwargs.get("timeout_sec", 15), n, "timeout_sec")
    images = _broadcast_kwarg(
        kwargs.get("base_image", "tiny-agent-sandbox-py:local"), n, "base_image"
    )
    max_chars_list = _broadcast_kwarg(kwargs.get("max_chars", max_chars), n, "max_chars")
    exec_backend = executor or HardenedSubprocessExecutor()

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
            max_chars=int(max_chars_list[idx]),
        )
        scores.append(res.sparse_reward if mode == "sparse" else res.shaped_reward)
    return scores


def sparse_verifier_reward(
    completions: Sequence[Any],
    *,
    executor: VerifierExecutor | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible strict binary verifier reward.

    Returns ``1.0`` ONLY when:
      1. ``parse_model_completion`` succeeds,
      2. every patch applies strictly inside the isolated workspace via ``apply_exact_patch``, and
      3. the isolated executor returns ``passed=True`` AND ``nonce_verified=True``.
    Otherwise returns ``0.0``.
    """
    return _score_batch(completions, mode="sparse", executor=executor, **kwargs)


def shaped_verifier_reward(
    completions: Sequence[Any],
    *,
    executor: VerifierExecutor | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible shaped reward clipped strictly to ``[0.0, 1.0]``.

    Components:
      - ``0.0..0.7``: nonce-verified verifier test-pass fraction
      - ``+0.2``: strict JSON schema validity
      - ``+0.1``: clean execution (nonce verified, no timeout)
      - ``-0.0..0.25``: excess character length penalty above ``max_chars`` (default 1200)
    """
    return _score_batch(completions, mode="shaped", executor=executor, **kwargs)


def naive_unhardened_regex_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """INTENTIONALLY VULNERABLE baseline reward for reproducing reward-hack exploits only.

    Runs ``python -B -m unittest discover`` directly without ``grader_driver.py`` nonce
    authentication and trusts regex scraping of stderr via ``parse_unittest_output``.
    Do NOT use this for training!
    """
    n = len(completions)
    if n == 0:
        return []
    setup_list = _resolve_files_batch(
        kwargs, dict_key="setup_files", json_key="setup_files_json", n=n
    )
    tests_list = _resolve_files_batch(
        kwargs, dict_key="tests_files", json_key="tests_files_json", n=n
    )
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
            _materialize_files(ws, setup_list[idx], allow_tests_prefix=False)
            _materialize_files(td, tests_list[idx], allow_tests_prefix=True)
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
