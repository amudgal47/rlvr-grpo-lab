"""Strict Pydantic v2 schema for empirical GRPO ablation results."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")
    return float(value)


class SplitMetrics(BaseModel):
    """Held-out evaluation metrics for a single dataset split."""

    model_config = ConfigDict(extra="forbid")

    num_tasks: int = Field(ge=1)
    pass_at_1: float = Field(ge=0.0, le=1.0)
    schema_validity_rate: float = Field(ge=0.0, le=1.0)
    reward_hack_rate: float = Field(ge=0.0, le=1.0)
    mean_completion_chars: float = Field(ge=0.0)
    reward_mean: float
    reward_std: float = Field(ge=0.0)

    @field_validator(
        "pass_at_1",
        "schema_validity_rate",
        "reward_hack_rate",
        "mean_completion_chars",
        "reward_mean",
        "reward_std",
    )
    @classmethod
    def _validate_finite(cls, v: float, info) -> float:
        return _check_finite(v, info.field_name)


class StepCurvePoint(BaseModel):
    """Per-step training curve telemetry point."""

    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0)
    mean_reward: float
    kl: float = Field(ge=0.0)
    mean_completion_chars: float = Field(ge=0.0)

    @field_validator("mean_reward", "kl", "mean_completion_chars")
    @classmethod
    def _validate_finite(cls, v: float, info) -> float:
        return _check_finite(v, info.field_name)


class GrpoRunRecord(BaseModel):
    """Measured outcome of one ablation run (base, smoke, sparse, or shaped)."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["base", "smoke", "sparse", "shaped"]
    reward_mode: Literal["none", "sparse", "shaped"]
    executor: Literal["subprocess", "docker", "modal"]
    max_steps: int = Field(ge=0)
    kl_coef: float = Field(ge=0.0)
    precision: Literal["bf16", "fp16"]
    zero_std_rate: float = Field(ge=0.0, le=1.0)
    wall_clock_sec: float = Field(ge=0.0)
    peak_vram_gb: float = Field(ge=0.0)
    eval_split: SplitMetrics
    benchmark_split: SplitMetrics
    curve: list[StepCurvePoint] = Field(default_factory=list)
    hf_repo_id: str | None = None

    @field_validator("kl_coef", "zero_std_rate", "wall_clock_sec", "peak_vram_gb")
    @classmethod
    def _validate_finite(cls, v: float, info) -> float:
        return _check_finite(v, info.field_name)


class GrpoAblationReport(BaseModel):
    """Top-level report artifact written to reports/grpo_ablation_results.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    timestamp_utc: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    gpu_name: str = Field(min_length=1)
    cost_usd: float = Field(ge=0.0)
    torch_version: str = Field(min_length=1)
    transformers_version: str = Field(min_length=1)
    trl_version: str = Field(min_length=1)
    peft_version: str = Field(min_length=1)
    caveats: list[str] = Field(default_factory=list)
    runs: list[GrpoRunRecord] = Field(min_length=1)

    @field_validator("cost_usd")
    @classmethod
    def _validate_cost(cls, v: float) -> float:
        return _check_finite(v, "cost_usd")
