"""Pure-Python tests for GRPO training settings and GPU launcher specs."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rlvr_lab.data.exporter import load_jsonl
from rlvr_lab.rewards.executor import HardenedSubprocessExecutor
from rlvr_lab.rewards.functions import sparse_verifier_reward
from rlvr_lab.train.modal_app import (
    DEFAULT_MODAL_TRAIN_FILE,
    TINY_AGENT_SANDBOX_PIP_SPEC,
    build_modal_job_spec,
    validate_reward_mode,
)
from rlvr_lab.train.runcrate_job import build_runcrate_command
from rlvr_lab.train.train_grpo import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_MODEL_NAME,
    apply_vram_env,
    build_grpo_settings,
    build_training_rows,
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
    cmd = build_runcrate_command(
        model_name="Qwen/Qwen3-0.6B",
        reward_mode="shaped",
        executor_kind="docker",
        smoke_test=True,
        max_completion_length=256,
        learning_rate=2e-5,
    )
    assert "--reward" in cmd and "shaped" in cmd
    assert "--executor" in cmd and "docker" in cmd
    assert "--max-completion-length" in cmd and "256" in cmd
    assert "--learning-rate" in cmd and "2e-05" in cmd
    assert "--smoke-test" in cmd

    spec = build_modal_job_spec(reward_mode="sparse", smoke_test=True, gpu="L4")
    assert spec["executor"] == "modal.Sandbox"
    assert spec["gpu"] == "L4"
    assert spec["train_file"] == DEFAULT_MODAL_TRAIN_FILE == "/data/train.jsonl"
    assert "v0.2.1" in TINY_AGENT_SANDBOX_PIP_SPEC
    assert spec["settings"]["executor_kind"] == "modal"  # type: ignore[index]


def test_modal_invalid_reward_mode_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported reward_mode"):
        validate_reward_mode("spares")
    with pytest.raises(ValueError, match="Unsupported reward_mode"):
        build_modal_job_spec(reward_mode="invalid")


def test_build_grpo_settings_validates_hyperparameters() -> None:
    with pytest.raises(ValueError, match="model_name"):
        build_grpo_settings(model_name="   ")
    with pytest.raises(ValueError, match="max_completion_length"):
        build_grpo_settings(max_completion_length=0)
    with pytest.raises(ValueError, match="learning_rate"):
        build_grpo_settings(learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        build_grpo_settings(learning_rate=-1e-5)


def test_build_training_rows_serializes_json_and_roundtrips_rewards() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    records = load_jsonl(repo_root / "data" / "train.jsonl")
    rows = build_training_rows(records)
    assert len(rows) == len(records)
    for row in rows:
        assert "setup_files" not in row
        assert "tests_files" not in row
        assert "gold_completion_json" not in row
        assert isinstance(row["setup_files_json"], str)
        assert isinstance(row["tests_files_json"], str)

    first_row = rows[0]
    first_rec = records[0]
    score = sparse_verifier_reward(
        [first_rec.gold_completion_json],
        setup_files_json=[first_row["setup_files_json"]],
        tests_files_json=[first_row["tests_files_json"]],
        task_id=[first_row["task_id"]],
        timeout_sec=[first_row["timeout_sec"]],
        executor=HardenedSubprocessExecutor(),
    )
    assert score == [1.0]
