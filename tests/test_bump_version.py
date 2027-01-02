"""Unit tests for scripts/bump_version.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "bump_version.py"


def _make_fake_repo(tmp_path: Path, version: str = "0.1.1") -> Path:
    (tmp_path / "src" / "rlvr_lab").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "rlvr-grpo-lab"\nversion = "{version}"\ndescription = "demo"\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "rlvr_lab" / "__init__.py").write_text(
        f'"""Package."""\n\n__version__ = "{version}"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_bump_version_dry_run_leaves_files_unchanged(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path, "0.1.1")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "0.2.0", "--root", str(repo), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "0.1.1" in proc.stdout
    assert "0.2.0" in proc.stdout
    assert "dry-run" in proc.stdout.lower()
    assert 'version = "0.1.1"' in (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert '__version__ = "0.1.1"' in (repo / "src" / "rlvr_lab" / "__init__.py").read_text(
        encoding="utf-8"
    )


def test_bump_version_applies_to_temp_copy(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path, "0.1.1")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "0.2.0", "--root", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'version = "0.2.0"' in (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert '__version__ = "0.2.0"' in (repo / "src" / "rlvr_lab" / "__init__.py").read_text(
        encoding="utf-8"
    )


def test_bump_version_rejects_invalid_semver(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path, "0.1.1")
    for bad in ("0.2", "v0.2.0", "0.2.0-rc1", "abc"):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), bad, "--root", str(repo)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert 'version = "0.1.1"' in (repo / "pyproject.toml").read_text(encoding="utf-8")


def test_bump_version_refuses_symlinks(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path, "0.1.1")
    outside = tmp_path / "outside.toml"
    outside.write_text(
        '[project]\nname = "rlvr-grpo-lab"\nversion = "0.1.1"\ndescription = "demo"\n',
        encoding="utf-8",
    )
    pyproject = repo / "pyproject.toml"
    pyproject.unlink()
    pyproject.symlink_to(outside)

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "0.2.0", "--root", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "symlink" in proc.stderr.lower()
    assert 'version = "0.1.1"' in outside.read_text(encoding="utf-8")
    assert '__version__ = "0.1.1"' in (repo / "src" / "rlvr_lab" / "__init__.py").read_text(
        encoding="utf-8"
    )
