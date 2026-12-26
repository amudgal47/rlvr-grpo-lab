"""Thin pluggable launcher for dedicated Runcrate GPU instances with native Docker."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from typing import Literal

from rlvr_lab.train.train_grpo import apply_vram_env, build_grpo_settings, run_training


def build_runcrate_command(
    *,
    reward_mode: Literal["sparse", "shaped"] = "sparse",
    executor_kind: Literal["docker", "modal", "subprocess"] = "docker",
    smoke_test: bool = True,
    train_file: str = "data/train.jsonl",
    output_dir: str = "outputs/runcrate-grpo",
    max_steps: int = 20,
) -> list[str]:
    """Return the exact ``uv run python -m rlvr_lab.train.train_grpo`` argv for Runcrate."""
    cmd = [
        "uv",
        "run",
        "--extra",
        "train",
        "python",
        "-m",
        "rlvr_lab.train.train_grpo",
        "--train-file",
        train_file,
        "--output-dir",
        output_dir,
        "--reward",
        reward_mode,
        "--executor",
        executor_kind,
        "--max-steps",
        str(max_steps),
    ]
    if smoke_test:
        cmd.append("--smoke-test")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runcrate GPU GRPO launcher (native Docker)")
    parser.add_argument("--reward", choices=("sparse", "shaped"), default="sparse")
    parser.add_argument("--executor", choices=("docker", "modal", "subprocess"), default="docker")
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="outputs/runcrate-grpo")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print config and command only")
    args = parser.parse_args(argv)

    settings = build_grpo_settings(
        train_file=args.train_file,
        output_dir=args.output_dir,
        reward_mode=args.reward,
        executor_kind=args.executor,
        smoke_test=args.smoke_test,
        max_steps=args.max_steps,
    )
    cmd = build_runcrate_command(
        reward_mode=args.reward,
        executor_kind=args.executor,
        smoke_test=args.smoke_test,
        train_file=args.train_file,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
    )
    if args.dry_run:
        print(json.dumps({"command": cmd, "settings": settings.to_dict()}, indent=2))
        return 0

    if args.executor == "docker" and shutil.which("docker") is None:
        raise RuntimeError(
            "Docker binary not found. On Runcrate ensure native Docker is installed, "
            "or use Modal (`src/rlvr_lab/train/modal_app.py --executor modal`)."
        )
    if args.executor == "docker":
        subprocess.run(["docker", "info"], check=True, capture_output=True)

    apply_vram_env(settings)
    run_training(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
