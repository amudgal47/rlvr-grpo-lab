"""Thin pluggable launcher for dedicated Runcrate GPU instances with native Docker.

Note: ``apply_policy_regularizers()`` is a pure-Python offline/post-hoc reward helper.
``--kl-coef`` and ``--entropy-coef`` are not yet wired into ``TRL GRPOConfig``/``GRPOTrainer``
(``trl>=1.3.0`` has not been imported/verified on GPU here); passing non-zero values fails
closed with ``NotImplementedError`` inside ``run_training()``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from typing import Literal

from rlvr_lab.rewards.functions import DEFAULT_MAX_CHARS, DEFAULT_PENALTY_WINDOW_CHARS
from rlvr_lab.train.train_grpo import (
    DEFAULT_MODEL_NAME,
    apply_vram_env,
    build_grpo_settings,
    run_training,
)


def build_runcrate_command(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    reward_mode: Literal["sparse", "shaped"] = "sparse",
    executor_kind: Literal["docker", "modal", "subprocess"] = "docker",
    smoke_test: bool = True,
    train_file: str = "data/train.jsonl",
    output_dir: str = "outputs/runcrate-grpo",
    max_steps: int = 20,
    max_completion_length: int = 512,
    learning_rate: float = 1e-5,
    max_chars: int = DEFAULT_MAX_CHARS,
    penalty_window_chars: int = DEFAULT_PENALTY_WINDOW_CHARS,
    kl_coef: float = 0.0,
    entropy_coef: float = 0.0,
    enable_thinking: bool = False,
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
        "--model-name",
        model_name,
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
        "--max-completion-length",
        str(max_completion_length),
        "--learning-rate",
        str(learning_rate),
        "--max-chars",
        str(max_chars),
        "--penalty-window-chars",
        str(penalty_window_chars),
        "--kl-coef",
        str(kl_coef),
        "--entropy-coef",
        str(entropy_coef),
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    if smoke_test:
        cmd.append("--smoke-test")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runcrate GPU GRPO launcher (native Docker)")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reward", choices=("sparse", "shaped"), default="sparse")
    parser.add_argument("--executor", choices=("docker", "modal", "subprocess"), default="docker")
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="outputs/runcrate-grpo")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--penalty-window-chars", type=int, default=DEFAULT_PENALTY_WINDOW_CHARS)
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="Not yet wired into TRL GRPOTrainer; non-zero fails closed in run_training().",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.0,
        help="Not yet wired into TRL GRPOTrainer; non-zero fails closed in run_training().",
    )
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print config and command only")
    args = parser.parse_args(argv)

    settings = build_grpo_settings(
        model_name=args.model_name,
        train_file=args.train_file,
        output_dir=args.output_dir,
        reward_mode=args.reward,
        executor_kind=args.executor,
        smoke_test=args.smoke_test,
        max_steps=args.max_steps,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        max_chars=args.max_chars,
        penalty_window_chars=args.penalty_window_chars,
        kl_coef=args.kl_coef,
        entropy_coef=args.entropy_coef,
        enable_thinking=args.enable_thinking,
    )
    cmd = build_runcrate_command(
        model_name=args.model_name,
        reward_mode=args.reward,
        executor_kind=args.executor,
        smoke_test=args.smoke_test,
        train_file=args.train_file,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        max_chars=args.max_chars,
        penalty_window_chars=args.penalty_window_chars,
        kl_coef=args.kl_coef,
        entropy_coef=args.entropy_coef,
        enable_thinking=args.enable_thinking,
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
        probe = subprocess.run(["docker", "info"], check=False, capture_output=True, text=True)
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip()
            raise RuntimeError(
                f"`docker info` failed (exit {probe.returncode}): {detail or 'no output'}"
            )

    apply_vram_env(settings)
    run_training(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
