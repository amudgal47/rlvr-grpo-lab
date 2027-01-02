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
  - ``gVisorExecutor``: invokes Docker CLI with ``--runtime=runsc`` and strict
    read-only/airgapped flags wrapping ``grader_driver.py`` with sentinel stdout
    envelope verification (not executed live in local CPU tests).
  - ``FirecrackerExecutor``: pure-Python airgapped microVM verifier skeleton with
    read-only rootfs, no network interfaces, vsock IPC spec, and nonce-authenticated
    envelope verification (not executed live without Linux ``/dev/kvm``).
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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agent_sandbox.runtime.safety import check_no_special_files, redact_secrets, truncate_utf8
from agent_sandbox.schemas.models import CheckResult, TaskManifest, VerifierResult
from agent_sandbox.tasks import LoadedTask
from agent_sandbox.verifier import grader_driver as _grader_driver_mod
from agent_sandbox.verifier.scorer import (
    SeparateVerifier,
    verify_grader_envelope,
    verify_grader_stdout,
)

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


def _validate_nonempty_no_ctrl(value: Any, name: str, *, forbid_leading_dash: bool = True) -> str:
    """Reject empty strings, non-strings, control characters, and flag-like values."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    if forbid_leading_dash and value.lstrip().startswith("-"):
        raise ValueError(f"{name} must not start with '-'")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    """Reject booleans, non-integers, and integers < 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _fail_closed_result(check_name: str, detail: str, logs: str) -> VerifierResult:
    """Build a standardized fail-closed VerifierResult (score=0.0, passed=False)."""
    return VerifierResult(
        score=0.0,
        passed=False,
        environment_mode="separate",
        nonce_verified=False,
        checks=[
            CheckResult(name="nonce_verified", passed=False, detail=detail),
            CheckResult(name=check_name, passed=False, detail=detail),
        ],
        grader_logs=logs,
    )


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


class gVisorExecutor:
    """Hardened Docker + gVisor (``runsc``) CLI verifier wrapping ``grader_driver.py``.

    Runs with ``--network=none``, ``--read-only``, ``--cap-drop=ALL``,
    ``no-new-privileges``, non-root UID ``10001:10001``, PID/memory/CPU limits, and
    read-only ``/workspace``, ``/tests``, and ``/grader`` mounts. Never mounts a writable
    host report directory; authenticates the driver's sentinel stdout envelope with a
    host-generated nonce via ``verify_grader_stdout``.
    """

    name = "gvisor"

    def __init__(
        self,
        *,
        docker_binary: str = "docker",
        runtime: str = "runsc",
        command_runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    ) -> None:
        self.docker_binary = _validate_nonempty_no_ctrl(docker_binary, "docker_binary")
        self.runtime = _validate_nonempty_no_ctrl(runtime, "runtime")
        self._command_runner = command_runner

    def _check_runtime_available(self) -> None:
        if shutil.which(self.docker_binary) is None:
            raise RuntimeError(
                f"gVisorExecutor requires '{self.docker_binary}' with runtime '{self.runtime}'. "
                "Install Docker and gVisor (`runsc`), register the runtime in "
                "/etc/docker/daemon.json, or switch to --executor subprocess / docker / modal."
            )
        try:
            probe = subprocess.run(
                [self.docker_binary, "info", "--format", "{{json .Runtimes}}"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(
                f"Failed to probe `{self.docker_binary} info` for runtime '{self.runtime}': {exc}"
            ) from exc
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip()
            raise RuntimeError(
                f"`{self.docker_binary} info` failed (exit {probe.returncode}): "
                f"{detail or 'no output'}. Ensure Docker daemon is running and runtime "
                f"'{self.runtime}' is configured."
            )
        raw = probe.stdout.strip()
        if raw:
            try:
                runtimes = json.loads(raw)
            except json.JSONDecodeError:
                runtimes = None
            if isinstance(runtimes, dict) and self.runtime not in runtimes:
                available = ", ".join(sorted(runtimes.keys())) or "none"
                raise RuntimeError(
                    f"Docker runtime {self.runtime!r} is not registered in "
                    f"`{self.docker_binary} info` (available: {available}). "
                    "Install gVisor (`runsc`) and register it in /etc/docker/daemon.json, "
                    "or switch to another --executor."
                )

    def build_docker_command(
        self,
        *,
        task_id: str,
        container_name: str,
        workspace_dir: Path,
        tests_dir: Path,
        grader_dir: Path,
        nonce: str,
        timeout_sec: int,
        base_image: str,
    ) -> list[str]:
        """Build the hardened ``docker run --runtime=runsc`` command list."""
        return [
            self.docker_binary,
            "run",
            "--rm",
            "--name",
            container_name,
            f"--runtime={self.runtime}",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "10001:10001",
            "--pids-limit",
            "64",
            "--memory",
            "512m",
            "--cpus",
            "1",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-e",
            f"GRADER_NONCE={nonce}",
            "-e",
            "GRADER_WORKSPACE=/workspace",
            "-e",
            "GRADER_TESTS=/tests",
            "-e",
            f"GRADER_TIMEOUT={timeout_sec}",
            "--label",
            "app=rlvr-grpo-lab",
            "--label",
            "role=verifier",
            "--label",
            f"task_id={task_id}",
            "-v",
            f"{workspace_dir}:/workspace:ro",
            "-v",
            f"{tests_dir}:/tests:ro",
            "-v",
            f"{grader_dir}:/grader:ro",
            base_image,
            "python",
            "-B",
            "/grader/grader_driver.py",
        ]

    def verify(
        self,
        *,
        task_id: str,
        workspace_dir: Path,
        tests_dir: Path,
        timeout_sec: int = 15,
        base_image: str = "tiny-agent-sandbox-py:local",
    ) -> VerifierResult:
        _validate_positive_int(timeout_sec, "timeout_sec")
        clean_image = _validate_nonempty_no_ctrl(base_image, "base_image")
        ws = workspace_dir.resolve()
        td = tests_dir.resolve()
        check_no_special_files(ws)
        check_no_special_files(td)
        safe_task_id = _sanitize_task_id(task_id)

        if self._command_runner is None:
            self._check_runtime_available()

        nonce = secrets.token_hex(16)
        container_name = f"rlvr-gvisor-{safe_task_id[:32]}-{secrets.token_hex(6)}"
        cmd_timeout = timeout_sec + 10

        with tempfile.TemporaryDirectory(prefix=f"rlvr-gvisor-{safe_task_id}-") as tmp:
            grader_dir = Path(tmp) / "grader"
            grader_dir.mkdir(mode=0o755)
            os.chmod(grader_dir, 0o755)
            driver_copy = grader_dir / "grader_driver.py"
            shutil.copyfile(GRADER_DRIVER_PATH, driver_copy)
            os.chmod(driver_copy, 0o644)

            cmd = self.build_docker_command(
                task_id=safe_task_id,
                container_name=container_name,
                workspace_dir=ws,
                tests_dir=td,
                grader_dir=grader_dir,
                nonce=nonce,
                timeout_sec=timeout_sec,
                base_image=clean_image,
            )
            try:
                if self._command_runner is not None:
                    proc = self._command_runner(cmd, timeout=cmd_timeout)
                else:
                    proc = subprocess.run(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=cmd_timeout,
                        check=False,
                    )
            except subprocess.TimeoutExpired:
                if self._command_runner is None:
                    try:
                        subprocess.run(
                            [self.docker_binary, "rm", "-f", container_name],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=5,
                            check=False,
                        )
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                return _fail_closed_result(
                    "child_completed",
                    "timed out waiting for gvisor container",
                    "gvisor container time budget exhausted",
                )
            except OSError as exc:
                raise RuntimeError(
                    f"gVisorExecutor failed to invoke '{self.docker_binary}': {exc}"
                ) from exc

        raw_out = getattr(proc, "stdout", "") or ""
        raw_err = getattr(proc, "stderr", "") or ""
        exit_code = getattr(proc, "returncode", None)
        stdout_text = (
            raw_out.decode("utf-8", errors="replace")
            if isinstance(raw_out, bytes)
            else str(raw_out)
        )
        stderr_text = (
            raw_err.decode("utf-8", errors="replace")
            if isinstance(raw_err, bytes)
            else str(raw_err)
        )
        result = verify_grader_stdout(stdout_text, nonce)
        if exit_code not in (0, None) and not result.passed:
            extra_log = f"gvisor docker exit_code={exit_code}"
            if stderr_text.strip():
                safe_stderr = truncate_utf8(
                    redact_secrets(stderr_text.strip()), max_bytes=4096
                )
                extra_log = f"{extra_log}\n{safe_stderr}"
            merged = (
                f"{result.grader_logs}\n{extra_log}".strip() if result.grader_logs else extra_log
            )
            return result.model_copy(update={"grader_logs": merged})
        return result


@dataclass(frozen=True)
class FirecrackerConfig:
    """Validated configuration for the airgapped Firecracker microVM executor skeleton."""

    firecracker_binary: str = "firecracker"
    kernel_path: str | None = None
    rootfs_path: str | None = None
    vcpu_count: int = 1
    mem_size_mib: int = 512
    vsock_port: int = 5252

    def __post_init__(self) -> None:
        _validate_nonempty_no_ctrl(self.firecracker_binary, "firecracker_binary")
        if self.kernel_path is not None:
            _validate_nonempty_no_ctrl(
                self.kernel_path, "kernel_path", forbid_leading_dash=False
            )
        if self.rootfs_path is not None:
            _validate_nonempty_no_ctrl(
                self.rootfs_path, "rootfs_path", forbid_leading_dash=False
            )
        _validate_positive_int(self.vcpu_count, "vcpu_count")
        _validate_positive_int(self.mem_size_mib, "mem_size_mib")
        port = _validate_positive_int(self.vsock_port, "vsock_port")
        if port > 0xFFFFFFFF:
            raise ValueError("vsock_port must fit in a 32-bit unsigned integer")


class FirecrackerExecutor:
    """Airgapped Firecracker microVM verifier executor skeleton.

    Builds a deterministic microVM configuration JSON with NO network device attached,
    a read-only rootfs drive, vsock IPC settings, timeout bound, and scrubbed nonce env.
    Supply ``vm_runner`` for CPU-only unit testing; live KVM/vsock transport is not yet
    implemented and fails closed with actionable prerequisite diagnostics when omitted.
    """

    name = "firecracker"

    def __init__(
        self,
        *,
        config: FirecrackerConfig | None = None,
        vm_runner: Callable[[dict[str, Any]], str | bytes] | None = None,
    ) -> None:
        self.config = config or FirecrackerConfig()
        self._vm_runner = vm_runner

    def _check_prerequisites(self) -> None:
        missing: list[str] = []
        if shutil.which(self.config.firecracker_binary) is None:
            missing.append(
                f"firecracker binary '{self.config.firecracker_binary}' not found on PATH"
            )
        if not Path("/dev/kvm").exists():
            missing.append("/dev/kvm not found (Linux KVM hardware virtualization required)")
        if self.config.kernel_path is None:
            missing.append("kernel_path is not configured")
        elif not Path(self.config.kernel_path).is_file():
            missing.append(f"kernel_path does not exist: {self.config.kernel_path}")
        if self.config.rootfs_path is None:
            missing.append("rootfs_path is not configured")
        elif not Path(self.config.rootfs_path).is_file():
            missing.append(f"rootfs_path does not exist: {self.config.rootfs_path}")
        if missing:
            raise RuntimeError(
                "FirecrackerExecutor prerequisites missing: "
                + "; ".join(missing)
                + ". Configure FirecrackerConfig on a Linux KVM host or use "
                "--executor gvisor / docker / modal / subprocess."
            )

    def build_microvm_config(
        self,
        *,
        task_id: str,
        workspace_dir: Path,
        tests_dir: Path,
        nonce: str,
        timeout_sec: int,
        base_image: str = "tiny-agent-sandbox-py:local",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Return JSON-serializable airgapped Firecracker microVM config."""
        safe_task_id = _sanitize_task_id(task_id)
        run_suffix = secrets.token_hex(4) if run_id is None else _sanitize_task_id(run_id)
        return {
            "boot-source": {
                "kernel_image_path": self.config.kernel_path or "",
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off",
            },
            "drives": [
                {
                    "drive_id": "rootfs",
                    "path_on_host": self.config.rootfs_path or "",
                    "is_root_device": True,
                    "is_read_only": True,
                }
            ],
            "machine-config": {
                "vcpu_count": self.config.vcpu_count,
                "mem_size_mib": self.config.mem_size_mib,
                "smt": False,
            },
            "network-interfaces": [],
            "vsock": {
                "guest_cid": 3,
                "uds_path": f"/tmp/rlvr-fc-{safe_task_id[:32]}-{run_suffix[:32]}.vsock",
                "port": self.config.vsock_port,
            },
            "verifier": {
                "task_id": safe_task_id,
                "base_image": base_image,
                "workspace_dir": str(workspace_dir.resolve()),
                "tests_dir": str(tests_dir.resolve()),
                "timeout_sec": timeout_sec,
                "env": {
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONUNBUFFERED": "1",
                    "GRADER_NONCE": nonce,
                    "GRADER_WORKSPACE": "/workspace",
                    "GRADER_TESTS": "/tests",
                    "GRADER_TIMEOUT": str(timeout_sec),
                },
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
        _validate_positive_int(timeout_sec, "timeout_sec")
        clean_image = _validate_nonempty_no_ctrl(base_image, "base_image")
        ws = workspace_dir.resolve()
        td = tests_dir.resolve()
        check_no_special_files(ws)
        check_no_special_files(td)

        if self._vm_runner is None:
            self._check_prerequisites()
            raise RuntimeError(
                "FirecrackerExecutor live guest-vsock transport is not yet implemented; "
                "supply a custom vm_runner or use --executor gvisor / docker / modal / subprocess."
            )

        nonce = secrets.token_hex(16)
        vm_config = self.build_microvm_config(
            task_id=task_id,
            workspace_dir=ws,
            tests_dir=td,
            nonce=nonce,
            timeout_sec=timeout_sec,
            base_image=clean_image,
        )
        try:
            raw_out = self._vm_runner(vm_config)
        except (TimeoutError, subprocess.TimeoutExpired):
            return _fail_closed_result(
                "child_completed",
                "timed out waiting for firecracker microVM",
                "firecracker microVM time budget exhausted",
            )

        raw_json = (
            raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else raw_out
        )
        if not raw_json.strip():
            return _fail_closed_result(
                "child_completed",
                "firecracker microVM returned empty envelope",
                "firecracker microVM did not emit a JSON envelope",
            )

        with tempfile.TemporaryDirectory(prefix="rlvr-fc-out-") as tmp:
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
    if normalized == "gvisor":
        return gVisorExecutor()
    if normalized == "firecracker":
        return FirecrackerExecutor()
    raise ValueError(
        f"Unknown executor kind {kind!r}; choose 'subprocess', 'docker', 'modal', "
        "'gvisor', or 'firecracker'"
    )
