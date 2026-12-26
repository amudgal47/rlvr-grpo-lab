"""GRPO training entrypoint for Qwen/Qwen3-0.6B with mandatory VRAM guardrails.

``build_grpo_settings(...)`` is pure-Python and testable on CPU without importing ``torch``
or ``trl``. Heavy GPU dependencies are imported lazily only inside ``run_training(...)``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from rlvr_lab.data.exporter import ExportedTask, load_jsonl
from rlvr_lab.rewards.executor import get_executor
from rlvr_lab.rewards.functions import shaped_verifier_reward, sparse_verifier_reward

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
VRAM_ENV_VARS: dict[str, str] = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


@dataclass(frozen=True)
class GrpoRunSettings:
    """Validated pure-Python configuration passed to LoRA + TRL GRPOConfig."""

    model_name: str = DEFAULT_MODEL_NAME
    train_file: str = "data/train.jsonl"
    output_dir: str = "outputs/grpo-qwen3-0.6b"
    reward_mode: Literal["sparse", "shaped"] = "sparse"
    executor_kind: Literal["subprocess", "docker", "modal"] = "docker"
    smoke_test: bool = False
    max_steps: int = 20
    num_generations: int = 4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_completion_length: int = 512
    learning_rate: float = 1e-5
    bf16: bool = True
    use_liger_kernel: bool = True
    padding_side: Literal["left"] = "left"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    lora_task_type: str = "CAUSAL_LM"
    env_vars: dict[str, str] = field(default_factory=lambda: dict(VRAM_ENV_VARS))

    def to_grpo_config_kwargs(self) -> dict[str, Any]:
        """Return kwargs directly consumable by ``trl.GRPOConfig``."""
        return {
            "output_dir": self.output_dir,
            "learning_rate": self.learning_rate,
            "max_steps": self.max_steps,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_generations": self.num_generations,
            "max_completion_length": self.max_completion_length,
            "bf16": self.bf16,
            "use_liger_kernel": self.use_liger_kernel,
            "logging_steps": 1,
            "save_strategy": "no" if self.smoke_test else "steps",
            "report_to": "none",
        }

    def to_lora_config_kwargs(self) -> dict[str, Any]:
        """Return kwargs directly consumable by ``peft.LoraConfig``."""
        return {
            "r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.lora_target_modules),
            "task_type": self.lora_task_type,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["lora_target_modules"] = list(self.lora_target_modules)
        return data


def build_grpo_settings(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    train_file: str | Path = "data/train.jsonl",
    output_dir: str | Path = "outputs/grpo-qwen3-0.6b",
    reward_mode: Literal["sparse", "shaped"] = "sparse",
    executor_kind: Literal["subprocess", "docker", "modal"] = "docker",
    smoke_test: bool = False,
    max_steps: int = 20,
    max_completion_length: int = 512,
    learning_rate: float = 1e-5,
) -> GrpoRunSettings:
    """Build a GRPO configuration enforcing all mandatory VRAM and tokenizer guardrails."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if max_completion_length < 1:
        raise ValueError("max_completion_length must be >= 1")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a positive finite number")
    if reward_mode not in ("sparse", "shaped"):
        raise ValueError(f"Unsupported reward_mode {reward_mode!r}; choose 'sparse' or 'shaped'")
    if executor_kind not in ("subprocess", "docker", "modal"):
        raise ValueError(
            f"Unsupported executor_kind {executor_kind!r}; choose 'subprocess', 'docker', 'modal'"
        )
    effective_steps = 2 if smoke_test else max_steps
    if effective_steps < 1:
        raise ValueError("max_steps must be >= 1")

    return GrpoRunSettings(
        model_name=model_name,
        train_file=str(train_file),
        output_dir=str(output_dir),
        reward_mode=reward_mode,
        executor_kind=executor_kind,
        smoke_test=smoke_test,
        max_steps=effective_steps,
        num_generations=4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        bf16=True,
        use_liger_kernel=True,
        padding_side="left",
        lora_r=16,
        lora_alpha=32,
        lora_target_modules=DEFAULT_LORA_TARGET_MODULES,
        lora_task_type="CAUSAL_LM",
        env_vars=dict(VRAM_ENV_VARS),
    )


def build_training_rows(records: Sequence[ExportedTask]) -> list[dict[str, Any]]:
    """Convert ``ExportedTask`` records into homogeneous HF ``Dataset.from_list`` rows.

    Serializes ``setup_files`` and ``tests_files`` as JSON strings to avoid Arrow
    heterogeneous-dict schema crashes and drops unused ``gold_completion_json``.
    """
    return [
        {
            "task_id": r.task_id,
            "split": r.split,
            "source": r.source,
            "prompt": r.prompt,
            "setup_files_json": json.dumps(r.setup_files),
            "tests_files_json": json.dumps(r.tests_files),
            "expected_files": list(r.expected_files),
            "timeout_sec": r.timeout_sec,
            "base_image": r.base_image,
        }
        for r in records
    ]


def apply_vram_env(settings: GrpoRunSettings) -> None:
    """Apply allocator env vars before initializing CUDA/PyTorch."""
    for key, value in settings.env_vars.items():
        os.environ[key] = value


def run_training(settings: GrpoRunSettings) -> Path:
    """Run GRPO LoRA training on GPU using lazy imports for heavy ML packages."""
    apply_vram_env(settings)
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from peft import LoraConfig  # type: ignore[import-not-found]
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Training requires optional GPU extras. Install with: `uv sync --extra train`."
        ) from exc

    records = load_jsonl(Path(settings.train_file))
    dataset = Dataset.from_list(build_training_rows(records))

    tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
    tokenizer.padding_side = settings.padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    executor = get_executor(settings.executor_kind)
    base_reward_fn = (
        sparse_verifier_reward if settings.reward_mode == "sparse" else shaped_verifier_reward
    )

    def reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        return base_reward_fn(completions, executor=executor, **kwargs)

    reward_func.__name__ = f"{settings.reward_mode}_verifier_reward"

    lora_config = LoraConfig(**settings.to_lora_config_kwargs())
    grpo_config = GRPOConfig(**settings.to_grpo_config_kwargs())

    trainer = GRPOTrainer(
        model=settings.model_name,
        args=grpo_config,
        reward_funcs=[reward_func],
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()

    out_path = Path(settings.output_dir)
    if not settings.smoke_test:
        out_path.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(out_path))
        tokenizer.save_pretrained(str(out_path))
    return out_path


def _parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RLVR GRPO trainer (Qwen3-0.6B + LoRA)")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="outputs/grpo-qwen3-0.6b")
    parser.add_argument("--reward", choices=("sparse", "shaped"), default="sparse")
    parser.add_argument("--executor", choices=("docker", "modal", "subprocess"), default="docker")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--smoke-test", action="store_true", help="Force max_steps=2")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli(argv)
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
    )
    run_training(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
