"""Thin pluggable serverless Modal launcher (L4/A100 GPU + modal.Sandbox verifier).

Usage on a machine with Modal configured:
    uv sync --extra modal
    modal token new
    modal run src/rlvr_lab/train/modal_app.py --reward sparse --smoke-test
"""

from __future__ import annotations

import importlib.util
from typing import Literal

from rlvr_lab.train.train_grpo import build_grpo_settings, run_training

DEFAULT_MODAL_GPU = "L4"
DEFAULT_MODAL_APP_NAME = "rlvr-grpo-lab"
DEFAULT_MODAL_TRAIN_FILE = "/data/train.jsonl"
DEFAULT_MODAL_OUTPUT_DIR = "/outputs/modal-grpo"
# Replace <org> with your Git hosting org before launching on Modal.
TINY_AGENT_SANDBOX_PIP_SPEC = (
    "tiny-agent-sandbox @ git+https://github.com/<org>/tiny-agent-sandbox.git@v0.2.1"
)


def validate_reward_mode(reward_mode: str) -> Literal["sparse", "shaped"]:
    """Explicitly validate reward mode instead of silently falling back on typos."""
    if reward_mode not in ("sparse", "shaped"):
        raise ValueError(f"Unsupported reward_mode {reward_mode!r}; choose 'sparse' or 'shaped'")
    return reward_mode  # type: ignore[return-value]


def _ensure_modal_installed() -> None:
    if importlib.util.find_spec("modal") is None:
        raise RuntimeError(
            "Modal launcher requires the optional 'modal' extra. "
            "Install it with: `uv sync --extra modal && modal token new`."
        )


def build_modal_job_spec(
    *,
    reward_mode: str = "sparse",
    smoke_test: bool = True,
    gpu: str = DEFAULT_MODAL_GPU,
    train_file: str = DEFAULT_MODAL_TRAIN_FILE,
    output_dir: str = DEFAULT_MODAL_OUTPUT_DIR,
    max_steps: int = 20,
) -> dict[str, object]:
    """Pure-Python spec describing the remote Modal GPU job (safe to inspect without modal)."""
    mode = validate_reward_mode(reward_mode)
    settings = build_grpo_settings(
        train_file=train_file,
        output_dir=output_dir,
        reward_mode=mode,
        executor_kind="modal",
        smoke_test=smoke_test,
        max_steps=max_steps,
    )
    return {
        "app_name": DEFAULT_MODAL_APP_NAME,
        "gpu": gpu,
        "train_file": train_file,
        "output_dir": output_dir,
        "executor": "modal.Sandbox",
        "sandbox_dep": TINY_AGENT_SANDBOX_PIP_SPEC,
        "settings": settings.to_dict(),
    }


def _create_app():
    _ensure_modal_installed()
    import modal  # type: ignore[import-not-found]

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(
            "pydantic>=2.10",
            "pyyaml>=6.0",
            "typer>=0.15",
            TINY_AGENT_SANDBOX_PIP_SPEC,
            "torch>=2.5",
            "transformers>=4.49",
            "datasets>=3.2",
            "trl>=1.3.0",
            "peft>=0.14",
            "accelerate>=1.3",
            "liger-kernel>=0.5",
            "modal>=0.73",
        )
        .add_local_python_source("rlvr_lab")
        .add_local_file("data/train.jsonl", DEFAULT_MODAL_TRAIN_FILE)
    )
    app = modal.App(DEFAULT_MODAL_APP_NAME, image=image)

    @app.function(gpu=DEFAULT_MODAL_GPU, timeout=1800)
    def train_remote(
        reward_mode: str = "sparse",
        smoke_test: bool = True,
        train_file: str = DEFAULT_MODAL_TRAIN_FILE,
        output_dir: str = DEFAULT_MODAL_OUTPUT_DIR,
        max_steps: int = 20,
    ) -> str:
        mode = validate_reward_mode(reward_mode)
        settings = build_grpo_settings(
            train_file=train_file,
            output_dir=output_dir,
            reward_mode=mode,
            executor_kind="modal",
            smoke_test=smoke_test,
            max_steps=max_steps,
        )
        out = run_training(settings)
        return str(out)

    @app.local_entrypoint()
    def entrypoint(
        reward: str = "sparse",
        smoke_test: bool = True,
        max_steps: int = 20,
        gpu: str = DEFAULT_MODAL_GPU,
        train_file: str = DEFAULT_MODAL_TRAIN_FILE,
        output_dir: str = DEFAULT_MODAL_OUTPUT_DIR,
    ) -> None:
        mode = validate_reward_mode(reward)
        fn = train_remote.with_options(gpu=gpu) if gpu != DEFAULT_MODAL_GPU else train_remote
        result = fn.remote(
            reward_mode=mode,
            smoke_test=smoke_test,
            train_file=train_file,
            output_dir=output_dir,
            max_steps=max_steps,
        )
        print(f"Modal GRPO training finished; adapter saved to {result}")

    return app


if importlib.util.find_spec("modal") is not None:  # pragma: no cover
    app = _create_app()
else:
    app = None
