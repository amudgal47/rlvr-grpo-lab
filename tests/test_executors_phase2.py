"""Unit tests for Phase 2 gVisor and Firecracker verifier executors (CPU-only, no live VMs)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from agent_sandbox.verifier.grader_driver import ENVELOPE_SENTINEL
from typer.testing import CliRunner

from rlvr_lab.cli import app as cli_app
from rlvr_lab.rewards.executor import (
    FirecrackerConfig,
    FirecrackerExecutor,
    get_executor,
    gVisorExecutor,
)
from rlvr_lab.train.runcrate_job import build_runcrate_command
from rlvr_lab.train.train_grpo import GrpoRunSettings, build_grpo_settings, run_training


def _make_dirs(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    td = tmp_path / "td"
    ws.mkdir()
    td.mkdir()
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (td / "test_calc.py").write_text(
        "import unittest\n"
        "from calc import add\n"
        "class T(unittest.TestCase):\n"
        "    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )
    return ws, td


def _valid_envelope(nonce: str, *, passed: bool = True) -> dict[str, Any]:
    return {
        "nonce": nonce,
        "timed_out": False,
        "exit_code": 0 if passed else 1,
        "child_completed": True,
        "child_result": {
            "total": 2,
            "failures": 0 if passed else 1,
            "errors": 0,
            "skipped": 0,
            "unexpected_successes": 0,
            "was_successful": passed,
        },
        "stdout": "",
        "stderr": "Ran 2 tests in 0.001s\n\nOK\n" if passed else "FAILED\n",
    }


def _extract_env_value(cmd: list[str], key: str) -> str:
    prefix = f"{key}="
    for idx, token in enumerate(cmd):
        if token == "-e" and idx + 1 < len(cmd) and cmd[idx + 1].startswith(prefix):
            return cmd[idx + 1][len(prefix) :]
    raise AssertionError(f"Missing env var {key} in command: {cmd}")


def _extract_mount_source(cmd: list[str], dest_suffix: str) -> Path:
    for idx, token in enumerate(cmd):
        if token == "-v" and idx + 1 < len(cmd) and cmd[idx + 1].endswith(dest_suffix):
            src = cmd[idx + 1][: -len(dest_suffix)]
            return Path(src)
    raise AssertionError(f"Missing mount ending with {dest_suffix!r} in command: {cmd}")


def test_get_executor_dispatches_all_five_backends() -> None:
    assert get_executor("subprocess").name == "subprocess"
    assert get_executor("docker").name == "docker"
    assert get_executor("modal").name == "modal"
    assert get_executor("gvisor").name == "gvisor"
    assert get_executor("firecracker").name == "firecracker"
    with pytest.raises(ValueError, match="firecracker"):
        get_executor("unknown-backend")


def test_gvisor_passes_hardening_flags_cleans_grader_dir_and_passes_gold(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)
    recorded_cmds: list[list[str]] = []
    recorded_timeouts: list[int] = []
    grader_dir_seen: list[Path] = []

    def fake_runner(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        recorded_timeouts.append(timeout)
        grader_dir = _extract_mount_source(cmd, ":/grader:ro")
        grader_dir_seen.append(grader_dir)
        assert (grader_dir / "grader_driver.py").is_file()
        nonce = _extract_env_value(cmd, "GRADER_NONCE")
        stdout = f"noise\n{ENVELOPE_SENTINEL}{json.dumps(_valid_envelope(nonce))}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    ex = gVisorExecutor(command_runner=fake_runner)
    res = ex.verify(task_id="Task-Gold!", workspace_dir=ws, tests_dir=td, timeout_sec=12)

    assert res.passed is True
    assert res.score == 1.0
    assert res.nonce_verified is True

    cmd = recorded_cmds[0]
    assert recorded_timeouts == [22]
    assert cmd[0] == "docker"
    assert cmd[1] == "run"
    for flag in (
        "--rm",
        "--runtime=runsc",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--pids-limit",
        "64",
        "--memory",
        "512m",
        "--cpus",
        "1",
    ):
        assert flag in cmd, f"missing flag {flag} in {cmd}"
    assert "no-new-privileges:true" in cmd
    assert "10001:10001" in cmd
    assert "/tmp:rw,noexec,nosuid,size=64m" in cmd
    assert f"{ws.resolve()}:/workspace:ro" in cmd
    assert f"{td.resolve()}:/tests:ro" in cmd
    # Never mounts a writable report directory or passes GRADER_OUT.
    assert not any(tok.startswith("GRADER_OUT=") for tok in cmd)
    assert not any(":rw" in tok and not tok.startswith("/tmp:") for tok in cmd)
    assert "task_id=task-gold" in cmd
    assert "python" in cmd and "/grader/grader_driver.py" in cmd
    # Temp grader dir must be removed after verify().
    assert len(grader_dir_seen) == 1
    assert not grader_dir_seen[0].exists()


def test_gvisor_rejects_spoofed_nonce_and_missing_envelope(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)

    def spoofed_runner(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        del timeout
        stdout = f"{ENVELOPE_SENTINEL}{json.dumps(_valid_envelope('deadbeef' * 4))}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    res_spoof = gVisorExecutor(command_runner=spoofed_runner).verify(
        task_id="spoof", workspace_dir=ws, tests_dir=td
    )
    assert res_spoof.passed is False
    assert res_spoof.score == 0.0
    assert res_spoof.nonce_verified is False

    def empty_runner(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        del timeout
        return subprocess.CompletedProcess(cmd, 1, stdout="no sentinel here\n", stderr="boom")

    res_missing = gVisorExecutor(command_runner=empty_runner).verify(
        task_id="missing", workspace_dir=ws, tests_dir=td
    )
    assert res_missing.passed is False
    assert res_missing.score == 0.0
    assert res_missing.nonce_verified is False


def test_gvisor_timeout_returns_fail_closed_and_cleans_grader_dir(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)
    grader_dir_seen: list[Path] = []

    def timeout_runner(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        grader_dir_seen.append(_extract_mount_source(cmd, ":/grader:ro"))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    res = gVisorExecutor(command_runner=timeout_runner).verify(
        task_id="slow", workspace_dir=ws, tests_dir=td, timeout_sec=3
    )
    assert res.passed is False
    assert res.score == 0.0
    assert res.nonce_verified is False
    assert any(not c.passed for c in res.checks)
    assert len(grader_dir_seen) == 1
    assert not grader_dir_seen[0].exists()


def test_gvisor_missing_binary_and_missing_runsc_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, td = _make_dirs(tmp_path)

    monkeypatch.setattr("rlvr_lab.rewards.executor.shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="docker"):
        gVisorExecutor().verify(task_id="t", workspace_dir=ws, tests_dir=td)

    monkeypatch.setattr("rlvr_lab.rewards.executor.shutil.which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(
        "rlvr_lab.rewards.executor.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout=json.dumps({"runc": {}}), stderr=""
        ),
    )
    with pytest.raises(RuntimeError, match="runsc"):
        gVisorExecutor().verify(task_id="t", workspace_dir=ws, tests_dir=td)

    monkeypatch.setattr(
        "rlvr_lab.rewards.executor.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 1, stdout="", stderr="cannot connect to Docker daemon"
        ),
    )
    with pytest.raises(RuntimeError, match="Docker daemon"):
        gVisorExecutor().verify(task_id="t", workspace_dir=ws, tests_dir=td)


def test_gvisor_input_validation_and_special_files(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)

    with pytest.raises(ValueError, match="runtime"):
        gVisorExecutor(runtime="")
    with pytest.raises(ValueError, match="runtime"):
        gVisorExecutor(runtime="runsc\n--privileged")
    with pytest.raises(ValueError, match="docker_binary"):
        gVisorExecutor(docker_binary="  ")

    ex = gVisorExecutor(
        command_runner=lambda cmd, *, timeout: subprocess.CompletedProcess(cmd, 0, "", "")
    )
    with pytest.raises(ValueError, match="timeout_sec"):
        ex.verify(task_id="t", workspace_dir=ws, tests_dir=td, timeout_sec=0)
    with pytest.raises(ValueError, match="timeout_sec"):
        ex.verify(task_id="t", workspace_dir=ws, tests_dir=td, timeout_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_image"):
        ex.verify(task_id="t", workspace_dir=ws, tests_dir=td, base_image="img\x00bad")
    with pytest.raises(ValueError, match="base_image"):
        ex.verify(task_id="t", workspace_dir=ws, tests_dir=td, base_image="")

    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    (ws / "bad_link.py").symlink_to(outside)
    with pytest.raises(Exception, match="symlink|special"):
        ex.verify(task_id="t", workspace_dir=ws, tests_dir=td)

    (ws / "bad_link.py").unlink()
    (td / "bad_test_link.py").symlink_to(outside)
    with pytest.raises(Exception, match="symlink|special"):
        ex.verify(task_id="t", workspace_dir=ws, tests_dir=td)


def test_firecracker_config_validation() -> None:
    cfg = FirecrackerConfig()
    assert cfg.firecracker_binary == "firecracker"
    assert cfg.vcpu_count == 1
    assert cfg.mem_size_mib == 512
    assert cfg.vsock_port == 5252

    for bad_kwargs in (
        {"firecracker_binary": ""},
        {"firecracker_binary": "   "},
        {"kernel_path": ""},
        {"rootfs_path": "  "},
        {"vcpu_count": 0},
        {"vcpu_count": True},
        {"mem_size_mib": -128},
        {"vsock_port": 0},
        {"vsock_port": True},
    ):
        with pytest.raises(ValueError):
            FirecrackerConfig(**bad_kwargs)  # type: ignore[arg-type]


def test_firecracker_builds_airgapped_config_and_authenticates_envelope(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)
    seen_configs: list[dict[str, Any]] = []

    def gold_vm_runner(cfg: dict[str, Any]) -> str:
        seen_configs.append(cfg)
        nonce = cfg["verifier"]["env"]["GRADER_NONCE"]
        return json.dumps(_valid_envelope(nonce, passed=True))

    fc_cfg = FirecrackerConfig(
        kernel_path="/opt/fc/vmlinux",
        rootfs_path="/opt/fc/rootfs.ext4",
        vcpu_count=2,
        mem_size_mib=256,
        vsock_port=6000,
    )
    ex = FirecrackerExecutor(config=fc_cfg, vm_runner=gold_vm_runner)
    res = ex.verify(task_id="FC-Task", workspace_dir=ws, tests_dir=td, timeout_sec=9)

    assert res.passed is True
    assert res.score == 1.0
    assert res.nonce_verified is True

    cfg = seen_configs[0]
    assert cfg["network-interfaces"] == []
    assert cfg["boot-source"]["kernel_image_path"] == "/opt/fc/vmlinux"
    assert cfg["drives"][0]["path_on_host"] == "/opt/fc/rootfs.ext4"
    assert cfg["drives"][0]["is_read_only"] is True
    assert cfg["machine-config"]["vcpu_count"] == 2
    assert cfg["machine-config"]["mem_size_mib"] == 256
    assert cfg["vsock"]["port"] == 6000
    assert cfg["verifier"]["task_id"] == "fc-task"
    assert cfg["verifier"]["timeout_sec"] == 9
    assert set(cfg["verifier"]["env"].keys()) == {
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
        "GRADER_NONCE",
        "GRADER_WORKSPACE",
        "GRADER_TESTS",
        "GRADER_TIMEOUT",
    }

    # Spoofed nonce rejected
    res_spoof = FirecrackerExecutor(
        config=fc_cfg,
        vm_runner=lambda _cfg: json.dumps(_valid_envelope("0" * 32, passed=True)),
    ).verify(task_id="fc-spoof", workspace_dir=ws, tests_dir=td)
    assert res_spoof.passed is False
    assert res_spoof.score == 0.0
    assert res_spoof.nonce_verified is False

    # Empty / corrupt stdout rejected
    for raw in ("", "not-json"):
        res_bad = FirecrackerExecutor(
            config=fc_cfg,
            vm_runner=lambda _cfg, _raw=raw: _raw,
        ).verify(task_id="fc-bad", workspace_dir=ws, tests_dir=td)
        assert res_bad.passed is False
        assert res_bad.score == 0.0
        assert res_bad.nonce_verified is False


def test_firecracker_timeout_and_special_files(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)

    def slow_vm(_cfg: dict[str, Any]) -> str:
        raise TimeoutError("microVM timed out")

    res = FirecrackerExecutor(vm_runner=slow_vm).verify(
        task_id="fc-slow", workspace_dir=ws, tests_dir=td
    )
    assert res.passed is False
    assert res.score == 0.0
    assert res.nonce_verified is False

    outside = tmp_path / "secret.py"
    outside.write_text("X = 1\n", encoding="utf-8")
    (ws / "sym.py").symlink_to(outside)
    with pytest.raises(Exception, match="symlink|special"):
        FirecrackerExecutor(vm_runner=lambda _cfg: "").verify(
            task_id="fc-sym", workspace_dir=ws, tests_dir=td
        )


def test_firecracker_missing_prerequisites_error_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, td = _make_dirs(tmp_path)
    monkeypatch.setattr("rlvr_lab.rewards.executor.shutil.which", lambda _name: None)
    real_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        if str(self) == "/dev/kvm":
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", _fake_exists)

    ex = FirecrackerExecutor(
        config=FirecrackerConfig(
            firecracker_binary="firecracker-custom",
            kernel_path=str(tmp_path / "missing-vmlinux"),
            rootfs_path=None,
        )
    )
    with pytest.raises(RuntimeError) as exc_info:
        ex.verify(task_id="fc", workspace_dir=ws, tests_dir=td)
    msg = str(exc_info.value)
    assert "firecracker-custom" in msg
    assert "/dev/kvm" in msg
    assert "missing-vmlinux" in msg
    assert "rootfs_path" in msg


def test_train_and_runcrate_accept_gvisor_and_firecracker_and_nonzero_reg_check() -> None:
    for kind in ("gvisor", "firecracker"):
        settings = build_grpo_settings(executor_kind=kind)  # type: ignore[arg-type]
        assert settings.executor_kind == kind
        cmd = build_runcrate_command(executor_kind=kind)  # type: ignore[arg-type]
        assert "--executor" in cmd and kind in cmd

    # kl_coef is now wired to GRPOConfig.beta (reject negative); entropy_coef still fails closed.
    with pytest.raises(ValueError, match="kl_coef"):
        run_training(GrpoRunSettings(kl_coef=-0.01))
    with pytest.raises(NotImplementedError, match="entropy_coef"):
        run_training(GrpoRunSettings(entropy_coef=-0.01))
    with pytest.raises(NotImplementedError, match="entropy_coef"):
        run_training(GrpoRunSettings(entropy_coef=-0.01))


def test_gvisor_container_name_decoupled_from_nonce(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)
    seen: list[tuple[str, str]] = []

    def fake_runner(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        del timeout
        name_idx = cmd.index("--name")
        container_name = cmd[name_idx + 1]
        nonce = _extract_env_value(cmd, "GRADER_NONCE")
        seen.append((container_name, nonce))
        stdout = f"{ENVELOPE_SENTINEL}{json.dumps(_valid_envelope(nonce))}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    ex = gVisorExecutor(command_runner=fake_runner)
    ex.verify(task_id="same-task", workspace_dir=ws, tests_dir=td)
    ex.verify(task_id="same-task", workspace_dir=ws, tests_dir=td)

    assert len(seen) == 2
    for container_name, nonce in seen:
        assert container_name.startswith("rlvr-gvisor-same-task-")
        assert nonce[:12] not in container_name
        assert nonce not in container_name
    assert seen[0][0] != seen[1][0]


def test_gvisor_redacts_and_truncates_stderr_on_nonzero_exit(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)
    secret_token = "sk-proj-1234567890abcdefghijklmnop"
    huge_noise = "x" * 10000

    def failing_runner(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        del timeout
        stderr = f"Authorization: Bearer {secret_token}\n{huge_noise}"
        return subprocess.CompletedProcess(cmd, 1, stdout="no envelope", stderr=stderr)

    res = gVisorExecutor(command_runner=failing_runner).verify(
        task_id="stderr-hygiene", workspace_dir=ws, tests_dir=td
    )
    assert res.passed is False
    assert secret_token not in res.grader_logs
    assert "REDACTED" in res.grader_logs or "redacted" in res.grader_logs.lower()
    assert len(res.grader_logs.encode("utf-8")) <= 5000


def test_firecracker_uds_path_unique_across_calls(tmp_path: Path) -> None:
    ws, td = _make_dirs(tmp_path)
    ex = FirecrackerExecutor(
        config=FirecrackerConfig(
            kernel_path="/opt/fc/vmlinux",
            rootfs_path="/opt/fc/rootfs.ext4",
        )
    )
    cfg1 = ex.build_microvm_config(
        task_id="same-task",
        workspace_dir=ws,
        tests_dir=td,
        nonce="a" * 32,
        timeout_sec=10,
    )
    cfg2 = ex.build_microvm_config(
        task_id="same-task",
        workspace_dir=ws,
        tests_dir=td,
        nonce="a" * 32,
        timeout_sec=10,
    )
    uds1 = cfg1["vsock"]["uds_path"]
    uds2 = cfg2["vsock"]["uds_path"]
    assert uds1.startswith("/tmp/rlvr-fc-same-task-") and uds1.endswith(".vsock")
    assert uds2.startswith("/tmp/rlvr-fc-same-task-") and uds2.endswith(".vsock")
    assert uds1 != uds2

    cfg_explicit = ex.build_microvm_config(
        task_id="same-task",
        workspace_dir=ws,
        tests_dir=td,
        nonce="a" * 32,
        timeout_sec=10,
        run_id="run42",
    )
    assert cfg_explicit["vsock"]["uds_path"] == "/tmp/rlvr-fc-same-task-run42.vsock"


def test_cli_eval_rejects_invalid_executor_cleanly(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text("", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(cli_app, ["eval", "--eval-file", str(eval_file), "--executor", "bogus"])
    assert result.exit_code == 2
    assert "Unknown executor kind" in result.output
