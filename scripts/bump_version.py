#!/usr/bin/env python3
"""Pure-stdlib semver bump script for pyproject.toml and src/rlvr_lab/__init__.py."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_PYPROJECT_VERSION_RE = re.compile(r'^(version\s*=\s*")(\d+\.\d+\.\d+)(")\s*$', re.MULTILINE)
_INIT_VERSION_RE = re.compile(r'^(__version__\s*=\s*")(\d+\.\d+\.\d+)(")\s*$', re.MULTILINE)


def _replace_version(
    path: Path, pattern: re.Pattern[str], new_version: str
) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 version line in {path}, found {len(matches)}")
    old_version = matches[0].group(2)
    updated = pattern.sub(rf"\g<1>{new_version}\g<3>", text, count=1)
    return old_version, updated


def bump_version(root: Path, new_version: str, *, dry_run: bool = False) -> list[str]:
    """Validate semver and update pyproject.toml and src/rlvr_lab/__init__.py."""
    if not _SEMVER_RE.fullmatch(new_version):
        raise ValueError(f"Invalid semver {new_version!r}; expected X.Y.Z (e.g. 0.2.0)")

    targets = [
        (root / "pyproject.toml", _PYPROJECT_VERSION_RE),
        (root / "src" / "rlvr_lab" / "__init__.py", _INIT_VERSION_RE),
    ]
    planned: list[tuple[Path, str, str]] = []
    for path, pattern in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
        old_version, updated = _replace_version(path, pattern, new_version)
        planned.append((path, old_version, updated))

    lines: list[str] = []
    prefix = "[dry-run] " if dry_run else ""
    for path, old_version, updated in planned:
        if not dry_run:
            path.write_text(updated, encoding="utf-8")
        lines.append(f"{prefix}{path.relative_to(root)}: {old_version} -> {new_version}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bump rlvr-grpo-lab version (X.Y.Z) in pyproject.toml and __init__.py."
    )
    parser.add_argument("version", help="New semver version (X.Y.Z).")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying files.",
    )
    args = parser.parse_args(argv)
    try:
        lines = bump_version(args.root.resolve(), args.version, dry_run=args.dry_run)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
