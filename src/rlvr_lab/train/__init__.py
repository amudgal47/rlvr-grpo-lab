"""GRPO training configuration and pluggable GPU launchers (Runcrate & Modal)."""

from rlvr_lab.train.train_grpo import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_MODEL_NAME,
    VRAM_ENV_VARS,
    GrpoRunSettings,
    apply_vram_env,
    build_grpo_settings,
)

__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "DEFAULT_MODEL_NAME",
    "VRAM_ENV_VARS",
    "GrpoRunSettings",
    "apply_vram_env",
    "build_grpo_settings",
]
