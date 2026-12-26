"""Pluggable isolated verifier executors so untrusted patches never run in the trainer process.

Backends:
  - ``HardenedSubprocessExecutor``: CPU-only default (macOS/Linux). Runs
    ``agent_sandbox.verifier.grader_driver.py`` out-of-process with scrubbed env,
    best-effort POSIX resource limits, and host-generated nonce verification.
  - ``DockerSandboxExecutor``: wraps ``agent_sandbox.verifier.SeparateVerifier``
    (local Docker or dedicated Runcrate GPU instances with native Docker).
  - ``ModalSandboxExecutor``: targets ``modal.Sandbox`` for serverless Modal GPUs
    without a Docker daemon; raises actionable instructions if ``modal`` is not installed.
"""

from __future__ import annotations

import importlib.util
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Protocol

from agent_sandbox.schemas.models import CheckResult, TaskManifest, VerifierResult
from agent_sandbox.tasks import LoadedTask
from agent_sandbox.verifier import grader_driver as _grader_driver_mod
from agent_sandbox.verifier.scorer import SeparateVerifier, verify_grader_envelope

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]

GRADER_DRIVER_PATH = Path(_grader_driver_mod.__file__).resolve()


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


def _make_preexec_limits(cpu_limit_sec: int, memory_limit_bytes: int | None):
    """Build a POSIX ``preexec_fn`` enforcing RLIMIT_CPU and optional RLIMIT_AS gracefully."""

    def _apply() -> None:
        if _resource is None:
            return
        try:
            soft, hard = _resource.getrlimit(_resource.RLIMIT_CPU)
            target = cpu_limit_sec if hard == _resource.RLIM_INFINITY else min(cpu_limit_sec, hard)
            if target > 0 and (soft == _resource.RLIM_INFINITY or target <= hard):
                _resource.setrlimit(_resource.RLIMIT_CPU, (target, hard))
        except (OSError, ValueError):
            pass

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
            except (OSError, ValueError):
                # macOS Darwin commonly rejects RLIMIT_AS for Python's virtual address layout.
                pass

    return _apply


class HardenedSubprocessExecutor:
    """CPU-only isolated subprocess executor using nonce-authenticated ``grader_driver.py``."""

    name = "subprocess"

    def __init__(self, *, memory_limit_mb: int | None = 512) -> None:
        self.memory_limit_bytes = (
            memory_limit_mb * 1024 * 1024 if memory_limit_mb is not None else None
        )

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
        safe_task_id = "".join(ch for ch in task_id if ch.isalnum() or ch in "-_") or "task"

        with tempfile.TemporaryDirectory(prefix=f"rlvr-grader-{safe_task_id}-") as tmp:
            result_file = Path(tmp) / "result.json"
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
            return verify_grader_envelope(result_file, nonce)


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
        with tempfile.TemporaryDirectory(prefix="rlvr-docker-task-") as tmp:
            task_root = Path(tmp)
            setup_dir = task_root / "setup"
            setup_dir.mkdir(parents=True)
            copied_tests = task_root / "tests"
            shutil.copytree(tests_dir.resolve(), copied_tests)
            manifest = TaskManifest(
                task_id=task_id if task_id and task_id[0].isalnum() else "rlvr-task",
                title=f"RLVR task {task_id}",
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
    def build_sandbox_payload(
        *,
        workspace_dir: Path,
        tests_dir: Path,
        nonce: str,
        timeout_sec: int,
    ) -> dict[str, Any]:
        """Serialize workspace, tests, and grader driver for remote Modal Sandbox execution."""
        ws_files = {
            p.relative_to(workspace_dir).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(workspace_dir.rglob("*"))
            if p.is_file()
        }
        test_files = {
            p.relative_to(tests_dir).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(tests_dir.rglob("*"))
            if p.is_file()
        }
        return {
            "workspace_files": ws_files,
            "tests_files": test_files,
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
        import base64
        import json

        modal = self._require_modal()
        nonce = secrets.token_hex(16)
        payload = self.build_sandbox_payload(
            workspace_dir=workspace_dir.resolve(),
            tests_dir=tests_dir.resolve(),
            nonce=nonce,
            timeout_sec=timeout_sec,
        )
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        bootstrap = (
            "import base64, json, os, pathlib, subprocess, sys\n"
            f"data = json.loads(base64.b64decode({encoded!r}).decode('utf-8'))\n"
            "for root, files in [('/tmp/workspace', data['workspace_files']), "
            "('/tmp/tests', data['tests_files'])]:\n"
            "    for rel, content in files.items():\n"
            "        p = pathlib.Path(root) / rel\n"
            "        p.parent.mkdir(parents=True, exist_ok=True)\n"
            "        p.write_text(content, encoding='utf-8')\n"
            "drv = pathlib.Path('/tmp/grader/grader_driver.py')\n"
            "drv.parent.mkdir(parents=True, exist_ok=True)\n"
            "drv.write_text(data['grader_driver_source'], encoding='utf-8')\n"
            "env = {**data['env'], "
            "'PATH': os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin')}\n"
            "subprocess.run([sys.executable, '-B', str(drv)], env=env, check=False)\n"
            "print(pathlib.Path('/tmp/grader_out/result.json').read_text(encoding='utf-8'))\n"
        )
        app = modal.App.lookup(self.app_name, create_if_missing=True)
        image = modal.Image.debian_slim(python_version=self.python_version)
        sb = modal.Sandbox.create(
            "python",
            "-B",
            "-c",
            bootstrap,
            app=app,
            image=image,
            timeout=timeout_sec + 20,
            block_network=True,
        )
        try:
            sb.wait()
            raw_json = sb.stdout.read()
        finally:
            sb.terminate()

        with tempfile.TemporaryDirectory(prefix="rlvr-modal-out-") as tmp:
            result_file = Path(tmp) / "result.json"
            result_file.write_text(raw_json, encoding="utf-8")
            return verify_grader_envelope(result_file, nonce)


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
