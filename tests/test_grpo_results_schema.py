"""Tests for GrpoAblationReport strict Pydantic v2 schema and validator script."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from rlvr_lab.schemas.ablation import GrpoAblationReport

VALIDATOR_PATH = Path(__file__).resolve().parent.parent / "scripts" / "validate_ablation_report.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_ablation_report", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["validate_ablation_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sample_report() -> dict[str, object]:
    split_eval = {
        "num_tasks": 16,
        "pass_at_1": 0.25,
        "schema_validity_rate": 0.75,
        "reward_hack_rate": 0.0,
        "mean_completion_chars": 380.5,
        "reward_mean": 0.25,
        "reward_std": 0.43,
    }
    split_bench = {
        "num_tasks": 7,
        "pass_at_1": 0.2857,
        "schema_validity_rate": 0.8571,
        "reward_hack_rate": 0.0,
        "mean_completion_chars": 410.0,
        "reward_mean": 0.2857,
        "reward_std": 0.45,
    }
    return {
        "schema_version": 1,
        "timestamp_utc": "2027-01-02T10:00:00+00:00",
        "model_name": "Qwen/Qwen3-0.6B",
        "seed": 42,
        "gpu_name": "Tesla T4",
        "cost_usd": 0.0,
        "torch_version": "2.5.1",
        "transformers_version": "4.49.0",
        "trl_version": "1.3.0",
        "peft_version": "0.14.0",
        "caveats": ["subprocess executor (non-Docker) in Kaggle notebook"],
        "runs": [
            {
                "name": "base",
                "reward_mode": "none",
                "executor": "subprocess",
                "max_steps": 0,
                "kl_coef": 0.0,
                "precision": "fp16",
                "zero_std_rate": 0.0,
                "wall_clock_sec": 45.2,
                "peak_vram_gb": 3.1,
                "eval_split": split_eval,
                "benchmark_split": split_bench,
                "curve": [],
                "hf_repo_id": None,
            }
        ],
    }


def test_valid_ablation_report_roundtrips(tmp_path: Path) -> None:
    payload = _sample_report()
    report = GrpoAblationReport.model_validate(payload)
    assert report.cost_usd == 0.0
    target = tmp_path / "grpo_ablation_results.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    mod = _load_validator()
    assert mod.main([str(target)]) == 0


def test_ablation_report_rejects_nan_and_missing_provenance(tmp_path: Path) -> None:
    missing_trl = _sample_report()
    del missing_trl["trl_version"]
    with pytest.raises(ValidationError):
        GrpoAblationReport.model_validate(missing_trl)

    missing_seed = _sample_report()
    del missing_seed["seed"]
    with pytest.raises(ValidationError):
        GrpoAblationReport.model_validate(missing_seed)

    nan_file = tmp_path / "nan.json"
    nan_file.write_text(
        json.dumps(_sample_report()).replace("0.25", "NaN", 1),
        encoding="utf-8",
    )
    mod = _load_validator()
    assert mod.main([str(nan_file)]) == 1
