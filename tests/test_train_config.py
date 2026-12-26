"""Pure-Python tests for GRPO training settings and GPU launcher specs."""

from __future__ import annotations

import os

import pytest

from rlvr_lab.train.modal_app import build_modal_job_spec
from rlvr_lab.train.runcrate_job import build_runcrate_command
from rlvr_lab.train.train_grpo import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_MODEL_NAME,
    apply_vram_env,
    build_grpo_settings,
)


def test_build_grpo_settings_enforces_mandatory_vram_guardrails() -> None:
    settings = build_grpo_settings(reward_mode="sparse", executor_kind="docker")
    assert settings.model_name == DEFAULT_MODEL_NAME == "Qwen/Qwen3-0.6B"
    assert settings.padding_side == "left"
    assert settings.bf16 is True
    assert settings.use_liger_kernel is True
    assert settings.num_generations == 4
    assert settings.per_device_train_batch_size == 1
    assert settings.gradient_accumulation_steps == 4
    assert settings.env_vars["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert settings.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    grpo_kwargs = settings.to_grpo_config_kwargs()
    assert grpo_kwargs["bf16"] is True
    assert grpo_kwargs["use_liger_kernel"] is True
    assert grpo_kwargs["num_generations"] == 4
    assert grpo_kwargs["per_device_train_batch_size"] == 1
    assert grpo_kwargs["gradient_accumulation_steps"] == 4

    lora_kwargs = settings.to_lora_config_kwargs()
    assert lora_kwargs["r"] == 16
    assert lora_kwargs["lora_alpha"] == 32
    assert lora_kwargs["task_type"] == "CAUSAL_LM"
    assert tuple(lora_kwargs["target_modules"]) == DEFAULT_LORA_TARGET_MODULES
    assert set(lora_kwargs["target_modules"]) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }


def test_smoke_test_forces_two_steps() -> None:
    settings = build_grpo_settings(smoke_test=True, max_steps=100, reward_mode="shaped")
    assert settings.max_steps == 2
    assert settings.to_grpo_config_kwargs()["max_steps"] == 2
    assert settings.to_grpo_config_kwargs()["save_strategy"] == "no"


def test_apply_vram_env_sets_allocator_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    settings = build_grpo_settings()
    apply_vram_env(settings)
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_runcrate_and_modal_launchers() -> None:
    cmd = build_runcrate_command(reward_mode="shaped", executor_kind="docker", smoke_test=True)
    assert "--reward" in cmd and "shaped" in cmd
    assert "--executor" in cmd and "docker" in cmd
    assert "--smoke-test" in cmd

    spec = build_modal_job_spec(reward_mode="sparse", smoke_test=True, gpu="L4")
    assert spec["executor"] == "modal.Sandbox"
    assert spec["gpu"] == "L4"
    assert spec["settings"]["executor_kind"] == "modal"  # type: ignore[index]
