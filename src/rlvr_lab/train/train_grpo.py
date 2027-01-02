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

import yaml

from rlvr_lab.data.exporter import ExportedTask, load_jsonl
from rlvr_lab.rewards.executor import get_executor
from rlvr_lab.rewards.functions import (
    DEFAULT_MAX_CHARS,
    DEFAULT_PENALTY_WINDOW_CHARS,
    shaped_verifier_reward,
    sparse_verifier_reward,
)

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"
EXECUTOR_CHOICES: tuple[str, ...] = ("subprocess", "docker", "modal", "gvisor", "firecracker")
ExecutorKind = Literal["subprocess", "docker", "modal", "gvisor", "firecracker"]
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
    """Validated pure-Python configuration passed to LoRA + TRL GRPOConfig.

    Note: ``kl_coef`` maps directly to ``trl.GRPOConfig(beta=kl_coef)``.
    ``entropy_coef`` is not yet wired into ``TRL GRPOConfig``/``GRPOTrainer``;
    ``run_training()`` fails closed with ``NotImplementedError`` if it is non-zero.
    """

    model_name: str = DEFAULT_MODEL_NAME
    train_file: str = "data/train.jsonl"
    output_dir: str = "outputs/grpo-qwen3-0.6b"
    reward_mode: Literal["sparse", "shaped"] = "sparse"
    executor_kind: ExecutorKind = "docker"
    smoke_test: bool = False
    max_steps: int = 20
    num_generations: int = 4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_completion_length: int = 512
    learning_rate: float = 1e-5
    max_chars: int = DEFAULT_MAX_CHARS
    penalty_window_chars: int = DEFAULT_PENALTY_WINDOW_CHARS
    kl_coef: float = 0.0
    entropy_coef: float = 0.0
    enable_thinking: bool = False
    precision: Literal["bf16", "fp16"] = "bf16"
    bf16: bool = True
    fp16: bool = False
    use_liger_kernel: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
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
            "bf16": self.precision == "bf16",
            "fp16": self.precision == "fp16",
            "beta": self.kl_coef,
            "use_liger_kernel": self.use_liger_kernel,
            "gradient_checkpointing": self.gradient_checkpointing,
            "seed": self.seed,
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


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _validate_nonneg_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return val


def build_grpo_settings(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    train_file: str | Path = "data/train.jsonl",
    output_dir: str | Path = "outputs/grpo-qwen3-0.6b",
    reward_mode: Literal["sparse", "shaped"] = "sparse",
    executor_kind: ExecutorKind = "docker",
    smoke_test: bool = False,
    max_steps: int = 20,
    max_completion_length: int = 512,
    learning_rate: float = 1e-5,
    max_chars: int = DEFAULT_MAX_CHARS,
    penalty_window_chars: int = DEFAULT_PENALTY_WINDOW_CHARS,
    kl_coef: float = 0.0,
    entropy_coef: float = 0.0,
    enable_thinking: bool = False,
    precision: Literal["bf16", "fp16"] = "bf16",
    use_liger_kernel: bool = True,
    seed: int = 42,
) -> GrpoRunSettings:
    """Build a GRPO configuration enforcing all mandatory VRAM and tokenizer guardrails."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(train_file, (str, Path)) or not str(train_file).strip():
        raise ValueError("train_file must be a non-empty string or Path")
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError("output_dir must be a non-empty string or Path")
    if not isinstance(smoke_test, bool):
        raise ValueError("smoke_test must be a boolean")
    max_completion_length = _validate_positive_int(max_completion_length, "max_completion_length")
    max_chars = _validate_positive_int(max_chars, "max_chars")
    penalty_window_chars = _validate_positive_int(penalty_window_chars, "penalty_window_chars")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0
    ):
        raise ValueError("learning_rate must be a positive finite number")
    kl_coef = _validate_nonneg_finite_float(kl_coef, "kl_coef")
    entropy_coef = _validate_nonneg_finite_float(entropy_coef, "entropy_coef")
    if not isinstance(enable_thinking, bool):
        raise ValueError("enable_thinking must be a boolean")
    if precision not in ("bf16", "fp16"):
        raise ValueError(f"Unsupported precision {precision!r}; choose 'bf16' or 'fp16'")
    if not isinstance(use_liger_kernel, bool):
        raise ValueError("use_liger_kernel must be a boolean")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if reward_mode not in ("sparse", "shaped"):
        raise ValueError(f"Unsupported reward_mode {reward_mode!r}; choose 'sparse' or 'shaped'")
    if executor_kind not in EXECUTOR_CHOICES:
        choices = ", ".join(repr(c) for c in EXECUTOR_CHOICES)
        raise ValueError(f"Unsupported executor_kind {executor_kind!r}; choose {choices}")
    effective_steps = 2 if smoke_test else _validate_positive_int(max_steps, "max_steps")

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
        learning_rate=float(learning_rate),
        max_chars=max_chars,
        penalty_window_chars=penalty_window_chars,
        kl_coef=kl_coef,
        entropy_coef=entropy_coef,
        enable_thinking=enable_thinking,
        precision=precision,
        bf16=(precision == "bf16"),
        fp16=(precision == "fp16"),
        use_liger_kernel=use_liger_kernel,
        gradient_checkpointing=True,
        seed=seed,
        padding_side="left",
        lora_r=16,
        lora_alpha=32,
        lora_target_modules=DEFAULT_LORA_TARGET_MODULES,
        lora_task_type="CAUSAL_LM",
        env_vars=dict(VRAM_ENV_VARS),
    )


_CONFIG_ALLOWED_KEYS = frozenset(
    {
        "model_name",
        "train_file",
        "output_dir",
        "reward_mode",
        "executor_kind",
        "smoke_test",
        "max_steps",
        "max_completion_length",
        "learning_rate",
        "max_chars",
        "penalty_window_chars",
        "kl_coef",
        "entropy_coef",
        "enable_thinking",
        "precision",
        "use_liger_kernel",
        "seed",
    }
)


def _load_raw_config_dict(path: Path | str) -> dict[str, Any]:
    """Read, parse, and allowlist-check a YAML or JSON config mapping."""
    cfg_path = Path(path)
    raw_text = cfg_path.read_text(encoding="utf-8")
    suffix = cfg_path.suffix.lower()
    if suffix == ".json":
        parsed = json.loads(raw_text)
    elif suffix in (".yaml", ".yml"):
        parsed = yaml.safe_load(raw_text)
    else:
        raise ValueError(
            f"Unsupported config file extension {cfg_path.suffix!r}; "
            "expected .yaml, .yml, or .json"
        )
    if not isinstance(parsed, dict):
        raise ValueError(f"Config file {cfg_path} must contain a top-level mapping/object")
    unknown = sorted(set(parsed) - _CONFIG_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"Unknown config keys in {cfg_path}: {unknown}")
    return parsed


def load_grpo_config(path: Path | str) -> GrpoRunSettings:
    """Load and validate a ``GrpoRunSettings`` config from a YAML or JSON file."""
    return build_grpo_settings(**_load_raw_config_dict(path))


def format_prompt_with_chat_template(
    prompt: str,
    tokenizer: Any | None = None,
    *,
    enable_thinking: bool = False,
) -> str:
    """Format ``prompt`` with the tokenizer chat template, disabling Qwen3 thinking by default.

    Calls ``tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
    tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)``.
    Falls back safely to returning ``prompt`` if ``tokenizer`` is ``None`` (or lacks
    ``apply_chat_template``), or to omitting ``enable_thinking`` if the tokenizer rejects it.
    """
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return str(rendered)


def build_training_rows(
    records: Sequence[ExportedTask],
    *,
    tokenizer: Any | None = None,
    enable_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Convert ``ExportedTask`` records into homogeneous HF ``Dataset.from_list`` rows.

    Serializes ``setup_files`` and ``tests_files`` as JSON strings to avoid Arrow
    heterogeneous-dict schema crashes and drops unused ``gold_completion_json``.
    """
    return [
        {
            "task_id": r.task_id,
            "split": r.split,
            "category": r.category,
            "source": r.source,
            "prompt": format_prompt_with_chat_template(
                r.prompt, tokenizer, enable_thinking=enable_thinking
            ),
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
    """Run GRPO LoRA training on GPU using lazy imports for heavy ML packages.

    ``kl_coef`` maps directly to ``GRPOConfig(beta=kl_coef)``. Raises ``NotImplementedError``
    if ``entropy_coef != 0.0`` because TRL does not expose a built-in entropy bonus knob.
    """
    if settings.kl_coef < 0.0 or not math.isfinite(settings.kl_coef):
        raise ValueError(f"kl_coef must be a non-negative finite number, got {settings.kl_coef!r}")
    if settings.entropy_coef != 0.0:
        raise NotImplementedError(
            "entropy_coef is not yet wired into TRL GRPOConfig/GRPOTrainer "
            "(apply_policy_regularizers() is a pure-Python offline/post-hoc reward helper only). "
            "Set entropy_coef=0.0 to run GRPO training without silently ignoring entropy bonus."
        )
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

    tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
    tokenizer.padding_side = settings.padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_jsonl(Path(settings.train_file))
    dataset = Dataset.from_list(
        build_training_rows(
            records,
            tokenizer=tokenizer,
            enable_thinking=settings.enable_thinking,
        )
    )

    executor = get_executor(settings.executor_kind)

    def reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        if settings.reward_mode == "shaped":
            return shaped_verifier_reward(
                completions,
                executor=executor,
                max_chars=settings.max_chars,
                penalty_window_chars=settings.penalty_window_chars,
                **kwargs,
            )
        return sparse_verifier_reward(completions, executor=executor, **kwargs)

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
    parser.add_argument("--config", default=None, help="Optional YAML/JSON config file path")
    parser.add_argument("--model-name", default=argparse.SUPPRESS)
    parser.add_argument("--train-file", default=argparse.SUPPRESS)
    parser.add_argument("--output-dir", default=argparse.SUPPRESS)
    parser.add_argument("--reward", choices=("sparse", "shaped"), default=argparse.SUPPRESS)
    parser.add_argument("--executor", choices=EXECUTOR_CHOICES, default=argparse.SUPPRESS)
    parser.add_argument("--max-steps", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max-completion-length", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--learning-rate", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--max-chars", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--penalty-window-chars", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=argparse.SUPPRESS,
        help="KL divergence penalty mapped to TRL GRPOConfig(beta=kl_coef).",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=argparse.SUPPRESS,
        help="Not yet wired into TRL GRPOTrainer; non-zero fails closed in run_training().",
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16"),
        default=argparse.SUPPRESS,
        help="Mixed precision mode (use fp16 on Kaggle/Colab T4 sm_75 GPUs).",
    )
    parser.add_argument(
        "--use-liger-kernel",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Enable/disable Liger fused kernels (disable on older T4 if unsupported).",
    )
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--smoke-test",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Force max_steps=2",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli(argv)
    raw_cfg: dict[str, Any] = {}
    if args.config is not None:
        raw_cfg = _load_raw_config_dict(args.config)

    cli_map = {
        "model_name": "model_name",
        "train_file": "train_file",
        "output_dir": "output_dir",
        "reward": "reward_mode",
        "executor": "executor_kind",
        "max_steps": "max_steps",
        "max_completion_length": "max_completion_length",
        "learning_rate": "learning_rate",
        "max_chars": "max_chars",
        "penalty_window_chars": "penalty_window_chars",
        "kl_coef": "kl_coef",
        "entropy_coef": "entropy_coef",
        "precision": "precision",
        "use_liger_kernel": "use_liger_kernel",
        "seed": "seed",
        "enable_thinking": "enable_thinking",
        "smoke_test": "smoke_test",
    }
    cli_overrides = {
        key_name: getattr(args, attr_name)
        for attr_name, key_name in cli_map.items()
        if hasattr(args, attr_name)
    }
    merged = raw_cfg | cli_overrides

    settings = build_grpo_settings(**merged)
    run_training(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
