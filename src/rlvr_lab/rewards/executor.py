"""Pluggable isolated verifier executors so untrusted patches never run in the trainer process.

Backends:
  - ``HardenedSubprocessExecutor``: CPU-only lab default (macOS/Linux). Runs
    ``agent_sandbox.verifier.grader_driver.py`` out-of-process with scrubbed env,
    best-effort POSIX resource limits, and host-generated nonce verification.
    **SECURITY LIMITATION:** Provides anti-spoof and timeout hygiene ONLY — NOT OS
    filesystem or network isolation. Do NOT use on untrusted code outside trusted CPU
    lab contexts or an OS-isolated backend (``DockerSandboxExecutor`` /
    ``ModalSandboxExecutor``).
  - ``DockerSandboxExecutor``: wraps ``agent_sandbox.verifier.SeparateVerifier``
    (local Docker or dedicated Runcrate GPU instances with native Docker).
  - ``ModalSandboxExecutor``: targets ``modal.Sandbox`` for serverless Modal GPUs
    without a Docker daemon; raises actionable instructions if ``modal`` is not installed.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Protocol

from agent_sandbox.runtime.safety import check_no_special_files
from agent_sandbox.schemas.models import CheckResult, TaskManifest, VerifierResult
from agent_sandbox.tasks import LoadedTask
from agent_sandbox.verifier import grader_driver as _grader_driver_mod
from agent_sandbox.verifier.scorer import SeparateVerifier, verify_grader_envelope

from rlvr_lab.schemas.completion import validate_safe_file_key

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

GRADER_DRIVER_PATH = Path(_grader_driver_mod.__file__).resolve()

_MODAL_BOOTSTRAP_SCRIPT = (
    "import base64, json, os, pathlib, subprocess, sys\n"
    "data = json.load(sys.stdin)\n"
    "def _safe_target(root_path: pathlib.Path, rel: str) -> pathlib.Path:\n"
    "    if not isinstance(rel, str) or '\\x00' in rel or '\\\\' in rel:\n"
    "        raise ValueError(f'invalid relative path: {rel!r}')\n"
    "    cleaned = rel.strip()\n"
    "    if not cleaned or cleaned == '.':\n"
    "        raise ValueError(f'empty or dot path forbidden: {rel!r}')\n"
    "    pure = pathlib.PurePosixPath(cleaned)\n"
    "    if pure.is_absolute() or '..' in pure.parts:\n"
    "        raise ValueError(f'unsafe relative path: {rel!r}')\n"
    "    target = (root_path / pure.as_posix()).resolve()\n"
    "    if not target.is_relative_to(root_path) or target == root_path:\n"
    "        raise ValueError(f'path escapes root: {rel!r}')\n"
    "    return target\n"
    "for root, text_key, bin_key in [\n"
    "    ('/tmp/workspace', 'workspace_files', 'workspace_binary_files'),\n"
    "    ('/tmp/tests', 'tests_files', 'tests_binary_files'),\n"
    "]:\n"
    "    root_p = pathlib.Path(root).resolve()\n"
    "    root_p.mkdir(parents=True, exist_ok=True)\n"
    "    for rel, content in data.get(text_key, {}).items():\n"
    "        p = _safe_target(root_p, rel)\n"
    "        p.parent.mkdir(parents=True, exist_ok=True)\n"
    "        p.write_text(content, encoding='utf-8')\n"
    "    for rel, b64_content in data.get(bin_key, {}).items():\n"
    "        p = _safe_target(root_p, rel)\n"
    "        p.parent.mkdir(parents=True, exist_ok=True)\n"
    "        p.write_bytes(base64.b64decode(b64_content))\n"
    "drv = pathlib.Path('/tmp/grader/grader_driver.py')\n"
    "drv.parent.mkdir(parents=True, exist_ok=True)\n"
    "drv.write_text(data['grader_driver_source'], encoding='utf-8')\n"
    "env = {**data['env'], 'PATH': os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin')}\n"
    "proc = subprocess.run([sys.executable, '-B', str(drv)], env=env, check=False)\n"
    "out = pathlib.Path('/tmp/grader_out/result.json')\n"
    "if not out.is_file():\n"
    "    sys.stderr.write(f'grader_driver produced no result.json (exit={proc.returncode})\\n')\n"
    "    sys.exit(proc.returncode or 1)\n"
    "sys.stdout.write(out.read_text(encoding='utf-8'))\n"
)


def _sanitize_task_id(task_id: str) -> str:
    """Normalize ``task_id`` to match ``TaskManifest`` pattern ``^[a-z0-9][a-z0-9_-]*$``."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "", task_id.lower()).lstrip("-_")
    return cleaned or "rlvr-task"


class VerifierExecutor(Protocol):
    """Protocol implemented by every isolated verifier execution backend."""

    name: str

    def verify(
        self,
        *,
        task_id: str,
        workspace_dir: Path,
        tests_dir: Path,
        timeout_sec: int = 15,
        base_image: str = "tiny-agent-sandbox-py:local",
    ) -> VerifierResult: ...


def _write_fork_safe_line(path: str, text: str) -> None:
    """Append one diagnostic line using low-level POSIX IO safe after ``fork()``."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, (text + "\n").encode("utf-8", errors="replace"))
        finally:
            os.close(fd)
    except OSError:
        pass


def _make_preexec_limits(
    cpu_limit_sec: int,
    memory_limit_bytes: int | None,
    *,
    report_path: str | None = None,
):
    """Build a POSIX ``preexec_fn`` enforcing RLIMIT_CPU and optional RLIMIT_AS.

    Any limit rejected by the host OS (common for ``RLIMIT_AS`` on macOS Darwin) is
    recorded to ``report_path`` so the parent can log and expose it instead of failing
    silently.
    """

    def _apply() -> None:
        if _resource is None:
            return
        try:
            soft, hard = _resource.getrlimit(_resource.RLIMIT_CPU)
            target = cpu_limit_sec if hard == _resource.RLIM_INFINITY else min(cpu_limit_sec, hard)
            if target > 0 and (soft == _resource.RLIM_INFINITY or target <= hard):
                _resource.setrlimit(_resource.RLIMIT_CPU, (target, hard))
        except (OSError, ValueError) as exc:
            if report_path is not None:
                _write_fork_safe_line(
                    report_path, f"RLIMIT_CPU ({cpu_limit_sec}s) not enforced: {exc}"
                )

        if memory_limit_bytes is not None and hasattr(_resource, "RLIMIT_AS"):
            try:
                _soft, hard = _resource.getrlimit(_resource.RLIMIT_AS)
                target = (
                    memory_limit_bytes
                    if hard == _resource.RLIM_INFINITY
                    else min(memory_limit_bytes, hard)
                )
                if target > 0:
                    _resource.setrlimit(_resource.RLIMIT_AS, (target, hard))
            except (OSError, ValueError) as exc:
                # macOS Darwin commonly rejects RLIMIT_AS for Python's virtual address layout.
                if report_path is not None:
                    _write_fork_safe_line(
                        report_path,
                        f"RLIMIT_AS ({memory_limit_bytes} bytes) not enforced: {exc}",
                    )

    return _apply


class HardenedSubprocessExecutor:
    """CPU-only subprocess executor using nonce-authenticated ``grader_driver.py``.

    **IMPORTANT:** This executor provides anti-spoof and timeout hygiene ONLY — it does
    **NOT** provide OS filesystem or network isolation. Use it strictly in trusted-code
    or local CPU lab contexts, or inside ``DockerSandboxExecutor`` /
    ``ModalSandboxExecutor`` for untrusted workloads.
    """

    name = "subprocess"

    def __init__(self, *, memory_limit_mb: int | None = 512) -> None:
        self.memory_limit_bytes = (
            memory_limit_mb * 1024 * 1024 if memory_limit_mb is not None else None
        )
        self.last_limit_warnings: list[str] = []

    def verify(
        self,
        *,
        task_id: str,
        workspace_dir: Path,
        tests_dir: Path,
        timeout_sec: int = 15,
        base_image: str = "tiny-agent-sandbox-py:local",
    ) -> VerifierResult:
        del base_image
        ws = workspace_dir.resolve()
        td = tests_dir.resolve()
        nonce = secrets.token_hex(16)
        safe_task_id = _sanitize_task_id(task_id)
        self.last_limit_warnings = []

        with tempfile.TemporaryDirectory(prefix=f"rlvr-grader-{safe_task_id}-") as tmp:
            result_file = Path(tmp) / "result.json"
            limit_report = Path(tmp) / "rlimit_warnings.log"
            scrubbed_env = {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "GRADER_NONCE": nonce,
                "GRADER_OUT": str(result_file),
                "GRADER_WORKSPACE": str(ws),
                "GRADER_TESTS": str(td),
                "GRADER_TIMEOUT": str(timeout_sec),
            }
            preexec_fn = _make_preexec_limits(
                cpu_limit_sec=max(timeout_sec + 2, 5),
                memory_limit_bytes=self.memory_limit_bytes,
                report_path=str(limit_report),
            )
            try:
                subprocess.run(
                    [sys.executable, "-B", str(GRADER_DRIVER_PATH)],
                    cwd=tmp,
                    env=scrubbed_env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec + 5,
                    check=False,
                    preexec_fn=preexec_fn if os.name == "posix" else None,
                )
            except subprocess.TimeoutExpired:
                self._record_limit_warnings(limit_report)
                return VerifierResult(
                    score=0.0,
                    passed=False,
                    environment_mode="separate",
                    nonce_verified=False,
                    checks=[
                        CheckResult(name="nonce_verified", passed=False, detail="driver timed out"),
                        CheckResult(
                            name="child_completed",
                            passed=False,
                            detail="timed out waiting for grader driver",
                        ),
                    ],
                    grader_logs="grader driver time budget exhausted",
                )
            self._record_limit_warnings(limit_report)
            return verify_grader_envelope(result_file, nonce)

    def _record_limit_warnings(self, report_path: Path) -> None:
        if not report_path.is_file():
            return
        lines = [
            ln.strip()
            for ln in report_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
        self.last_limit_warnings = lines
        for warning in lines:
            logger.warning("HardenedSubprocessExecutor: %s", warning)


class DockerSandboxExecutor:
    """Isolated sibling-container verifier wrapping ``agent_sandbox.verifier.SeparateVerifier``."""

    name = "docker"

    def __init__(self, verifier: SeparateVerifier | None = None) -> None:
        self._verifier = verifier or SeparateVerifier()

    def verify(
        self,
        *,
        task_id: str,
        workspace_dir: Path,
        tests_dir: Path,
        timeout_sec: int = 15,
        base_image: str = "tiny-agent-sandbox-py:local",
    ) -> VerifierResult:
        resolved_tests = tests_dir.resolve()
        check_no_special_files(resolved_tests)
        safe_task_id = _sanitize_task_id(task_id)

        with tempfile.TemporaryDirectory(prefix="rlvr-docker-task-") as tmp:
            task_root = Path(tmp)
            setup_dir = task_root / "setup"
            setup_dir.mkdir(parents=True)
            copied_tests = task_root / "tests"
            shutil.copytree(resolved_tests, copied_tests, symlinks=False)
            manifest = TaskManifest(
                task_id=safe_task_id,
                title=f"RLVR task {safe_task_id}",
                prompt="Automated post-rollout verification.",
                base_image=base_image,
                setup_dir="setup",
                tests_dir="tests",
                timeout_sec=timeout_sec,
            )
            loaded = LoadedTask(task_dir=task_root, manifest=manifest)
            return self._verifier.verify(loaded, workspace_dir.resolve())


class ModalSandboxExecutor:
    """Serverless ``modal.Sandbox`` verifier backend for Modal GPU jobs without Docker daemon."""

    name = "modal"

    def __init__(
        self,
        *,
        app_name: str = "rlvr-grpo-lab-verifier",
        python_version: str = "3.12",
        modal_module: Any | None = None,
    ) -> None:
        self.app_name = app_name
        self.python_version = python_version
        self._modal_module = modal_module

    def _require_modal(self) -> Any:
        if self._modal_module is not None:
            return self._modal_module
        if importlib.util.find_spec("modal") is None:
            raise RuntimeError(
                "ModalSandboxExecutor requires the optional 'modal' extra. "
                "Install it with: `uv sync --extra modal && modal token new` "
                "(or switch executor to `--executor docker` / `--executor subprocess`)."
            )
        import modal  # type: ignore[import-not-found]

        return modal

    @staticmethod
    def _snapshot_dir(
        root: Path, *, allow_tests_prefix: bool
    ) -> tuple[dict[str, str], dict[str, str]]:
        root_resolved = root.resolve()
        check_no_special_files(root_resolved)
        text_files: dict[str, str] = {}
        binary_files: dict[str, str] = {}
        for p in sorted(root_resolved.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root_resolved).as_posix()
            norm = validate_safe_file_key(rel, allow_tests_prefix=allow_tests_prefix)
            target = (root_resolved / norm).resolve()
            if not target.is_relative_to(root_resolved) or target == root_resolved:
                raise ValueError(f"Refusing to snapshot path outside directory: {rel!r}")
            raw = p.read_bytes()
            try:
                text_files[norm] = raw.decode("utf-8")
            except UnicodeDecodeError:
                binary_files[norm] = base64.b64encode(raw).decode("ascii")
        return text_files, binary_files

    @staticmethod
    def build_sandbox_payload(
        *,
        workspace_dir: Path,
        tests_dir: Path,
        nonce: str,
        timeout_sec: int,
    ) -> dict[str, Any]:
        """Serialize workspace, tests, and grader driver for remote Modal Sandbox execution."""
        ws_files, ws_bin = ModalSandboxExecutor._snapshot_dir(
            workspace_dir, allow_tests_prefix=False
        )
        test_files, test_bin = ModalSandboxExecutor._snapshot_dir(
            tests_dir, allow_tests_prefix=True
        )
        return {
            "workspace_files": ws_files,
            "workspace_binary_files": ws_bin,
            "tests_files": test_files,
            "tests_binary_files": test_bin,
            "grader_driver_source": GRADER_DRIVER_PATH.read_text(encoding="utf-8"),
            "env": {
                "PYTHONDONTWRITEBYTECODE": "1",
                "GRADER_NONCE": nonce,
                "GRADER_OUT": "/tmp/grader_out/result.json",
                "GRADER_WORKSPACE": "/tmp/workspace",
                "GRADER_TESTS": "/tmp/tests",
                "GRADER_TIMEOUT": str(timeout_sec),
            },
        }

    def verify(
        self,
        *,
        task_id: str,
        workspace_dir: Path,
        tests_dir: Path,
        timeout_sec: int = 15,
        base_image: str = "tiny-agent-sandbox-py:local",
    ) -> VerifierResult:
        del task_id, base_image
        modal = self._require_modal()
        nonce = secrets.token_hex(16)
        payload = self.build_sandbox_payload(
            workspace_dir=workspace_dir.resolve(),
            tests_dir=tests_dir.resolve(),
            nonce=nonce,
            timeout_sec=timeout_sec,
        )
        payload_bytes = json.dumps(payload).encode("utf-8")
        app = modal.App.lookup(self.app_name, create_if_missing=True)
        image = modal.Image.debian_slim(python_version=self.python_version)
        sb = modal.Sandbox.create(
            "python",
            "-B",
            "-c",
            _MODAL_BOOTSTRAP_SCRIPT,
            app=app,
            image=image,
            timeout=timeout_sec + 20,
            block_network=True,
        )
        try:
            sb.stdin.write(payload_bytes)
            sb.stdin.write_eof()
            sb.stdin.drain()
            wait_rc = sb.wait()
            exit_code = wait_rc if wait_rc is not None else getattr(sb, "returncode", None)
            raw_out = sb.stdout.read()
            raw_err = sb.stderr.read() if hasattr(sb, "stderr") and sb.stderr is not None else ""
        finally:
            sb.terminate()

        raw_json = (
            raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else raw_out
        )
        stderr_text = (
            raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else raw_err
        )
        if not raw_json.strip():
            detail = f"modal sandbox exited with code {exit_code}; result.json missing"
            if stderr_text.strip():
                detail = f"{detail}: {stderr_text.strip()}"
            return VerifierResult(
                score=0.0,
                passed=False,
                environment_mode="separate",
                nonce_verified=False,
                checks=[
                    CheckResult(name="nonce_verified", passed=False, detail=detail),
                    CheckResult(name="child_completed", passed=False, detail=detail),
                ],
                grader_logs=stderr_text.strip() or detail,
            )

        with tempfile.TemporaryDirectory(prefix="rlvr-modal-out-") as tmp:
            result_file = Path(tmp) / "result.json"
            result_file.write_text(raw_json, encoding="utf-8")
            result = verify_grader_envelope(result_file, nonce)
        if exit_code not in (0, None) and not result.passed:
            extra_log = f"modal sandbox exit_code={exit_code}"
            if stderr_text.strip():
                extra_log = f"{extra_log}\n{stderr_text.strip()}"
            merged = (
                f"{result.grader_logs}\n{extra_log}".strip() if result.grader_logs else extra_log
            )
            return result.model_copy(update={"grader_logs": merged})
        return result


def get_executor(kind: str = "subprocess") -> VerifierExecutor:
    """Instantiate a verifier executor backend by name."""
    normalized = kind.strip().lower()
    if normalized == "subprocess":
        return HardenedSubprocessExecutor()
    if normalized == "docker":
        return DockerSandboxExecutor()
    if normalized == "modal":
        return ModalSandboxExecutor()
    raise ValueError(f"Unknown executor kind {kind!r}; choose 'subprocess', 'docker', or 'modal'")
