"""Pure-Python tests for GRPO training settings and GPU launcher specs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rlvr_lab.data.exporter import load_jsonl
from rlvr_lab.rewards.executor import HardenedSubprocessExecutor
from rlvr_lab.rewards.functions import (
    DEFAULT_MAX_CHARS,
    DEFAULT_PENALTY_WINDOW_CHARS,
    sparse_verifier_reward,
)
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
    format_prompt_with_chat_template,
    load_grpo_config,
    run_training,
)
from rlvr_lab.train.train_grpo import (
    main as train_main,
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
    with pytest.raises(ValueError, match="train_file"):
        build_grpo_settings(train_file="   ")
    with pytest.raises(ValueError, match="output_dir"):
        build_grpo_settings(output_dir="")
    with pytest.raises(ValueError, match="smoke_test"):
        build_grpo_settings(smoke_test="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_completion_length"):
        build_grpo_settings(max_completion_length=0)
    with pytest.raises(ValueError, match="learning_rate"):
        build_grpo_settings(learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        build_grpo_settings(learning_rate=-1e-5)


def test_run_training_fails_closed_for_nonzero_entropy_and_wires_kl_beta() -> None:
    t4_settings = build_grpo_settings(
        kl_coef=0.04,
        precision="fp16",
        use_liger_kernel=False,
        seed=42,
    )
    grpo_kwargs = t4_settings.to_grpo_config_kwargs()
    assert grpo_kwargs["beta"] == pytest.approx(0.04)
    assert grpo_kwargs["bf16"] is False
    assert grpo_kwargs["fp16"] is True
    assert grpo_kwargs["use_liger_kernel"] is False
    assert grpo_kwargs["gradient_checkpointing"] is True
    assert grpo_kwargs["seed"] == 42

    with pytest.raises(NotImplementedError, match="entropy_coef"):
        run_training(build_grpo_settings(entropy_coef=0.01))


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


def test_grpo_settings_regularizer_and_length_fields() -> None:
    defaults = build_grpo_settings()
    assert defaults.max_chars == DEFAULT_MAX_CHARS
    assert defaults.penalty_window_chars == DEFAULT_PENALTY_WINDOW_CHARS
    assert defaults.kl_coef == 0.0
    assert defaults.entropy_coef == 0.0
    assert defaults.enable_thinking is False

    custom = build_grpo_settings(
        max_chars=900,
        penalty_window_chars=1500,
        kl_coef=0.04,
        entropy_coef=0.01,
        enable_thinking=True,
    )
    assert custom.max_chars == 900
    assert custom.penalty_window_chars == 1500
    assert custom.kl_coef == pytest.approx(0.04)
    assert custom.entropy_coef == pytest.approx(0.01)
    assert custom.enable_thinking is True

    for kwargs in (
        {"max_chars": 0},
        {"penalty_window_chars": 0},
        {"max_chars": True},
        {"kl_coef": -0.01},
        {"kl_coef": float("nan")},
        {"entropy_coef": -0.1},
        {"entropy_coef": float("inf")},
        {"kl_coef": True},
    ):
        with pytest.raises(ValueError):
            build_grpo_settings(**kwargs)  # type: ignore[arg-type]


def test_load_grpo_config_yaml_and_json_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_cfg = tmp_path / "run.yaml"
    yaml_cfg.write_text(
        "reward_mode: shaped\n"
        "executor_kind: subprocess\n"
        "max_steps: 12\n"
        "max_chars: 800\n"
        "penalty_window_chars: 1000\n"
        "kl_coef: 0.05\n"
        "entropy_coef: 0.02\n"
        "enable_thinking: false\n",
        encoding="utf-8",
    )
    s_yaml = load_grpo_config(yaml_cfg)
    assert s_yaml.reward_mode == "shaped"
    assert s_yaml.max_chars == 800
    assert s_yaml.penalty_window_chars == 1000
    assert s_yaml.kl_coef == pytest.approx(0.05)
    assert s_yaml.entropy_coef == pytest.approx(0.02)

    json_cfg = tmp_path / "run.json"
    json_cfg.write_text(json.dumps({"reward_mode": "sparse", "max_chars": 600}), encoding="utf-8")
    s_json = load_grpo_config(json_cfg)
    assert s_json.reward_mode == "sparse"
    assert s_json.max_chars == 600

    bad_key = tmp_path / "bad.yaml"
    bad_key.write_text("unknown_field: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_grpo_config(bad_key)

    bad_ext = tmp_path / "bad.toml"
    bad_ext.write_text("max_steps = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported config"):
        load_grpo_config(bad_ext)

    captured: list[object] = []
    monkeypatch.setattr("rlvr_lab.train.train_grpo.run_training", lambda s: captured.append(s))
    assert train_main(["--config", str(yaml_cfg), "--smoke-test", "--max-chars", "750"]) == 0
    assert len(captured) == 1
    assert captured[0].smoke_test is True  # type: ignore[attr-defined]
    assert captured[0].max_steps == 2  # type: ignore[attr-defined]
    assert captured[0].max_chars == 750  # type: ignore[attr-defined]
    assert captured[0].kl_coef == pytest.approx(0.05)  # type: ignore[attr-defined]

    # --no-smoke-test and --no-enable-thinking override YAML true values and preserve max_steps.
    true_cfg = tmp_path / "true_flags.yaml"
    true_cfg.write_text(
        "smoke_test: true\n"
        "enable_thinking: true\n"
        "max_steps: 12\n",
        encoding="utf-8",
    )
    captured.clear()
    assert (
        train_main(["--config", str(true_cfg), "--no-smoke-test", "--no-enable-thinking"]) == 0
    )
    assert len(captured) == 1
    assert captured[0].smoke_test is False  # type: ignore[attr-defined]
    assert captured[0].max_steps == 12  # type: ignore[attr-defined]
    assert captured[0].enable_thinking is False  # type: ignore[attr-defined]

    # String "false" for smoke_test in YAML must be rejected rather than treated as truthy.
    bad_smoke = tmp_path / "bad_smoke.yaml"
    bad_smoke.write_text('smoke_test: "false"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="smoke_test"):
        load_grpo_config(bad_smoke)


def test_runcrate_command_includes_new_reward_and_template_flags() -> None:
    cmd = build_runcrate_command(
        reward_mode="shaped",
        max_chars=900,
        penalty_window_chars=1200,
        kl_coef=0.05,
        entropy_coef=0.01,
        enable_thinking=True,
    )
    assert "--max-chars" in cmd and "900" in cmd
    assert "--penalty-window-chars" in cmd and "1200" in cmd
    assert "--kl-coef" in cmd and "0.05" in cmd
    assert "--entropy-coef" in cmd and "0.01" in cmd
    assert "--enable-thinking" in cmd


def test_format_prompt_with_chat_template_and_fallback() -> None:
    assert format_prompt_with_chat_template("hello", None, enable_thinking=False) == "hello"

    calls: list[dict[str, object]] = []

    class QwenLikeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            tag = "think" if enable_thinking else "nothink"
            return f"<{tag}>{messages[0]['content']}<assistant>"

    rendered = format_prompt_with_chat_template(
        "fix bug", QwenLikeTokenizer(), enable_thinking=False
    )
    assert rendered == "<nothink>fix bug<assistant>"
    assert calls[-1]["enable_thinking"] is False
    assert calls[-1]["tokenize"] is False
    assert calls[-1]["add_generation_prompt"] is True

    class LegacyTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            del tokenize, add_generation_prompt
            return f"LEGACY:{messages[0]['content']}"

    assert (
        format_prompt_with_chat_template("fix bug", LegacyTokenizer(), enable_thinking=False)
        == "LEGACY:fix bug"
    )

    repo_root = Path(__file__).resolve().parents[1]
    records = load_jsonl(repo_root / "data" / "train.jsonl")[:2]
    rows = build_training_rows(records, tokenizer=QwenLikeTokenizer(), enable_thinking=False)
    assert all(r["prompt"].startswith("<nothink>") for r in rows)


def test_arrow_roundtrip_uniform_columns_and_json_strings() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    records = load_jsonl(repo_root / "data" / "train.jsonl")
    rows = build_training_rows(records)
    assert rows

    expected_cols = set(rows[0].keys())
    for rec, row in zip(records, rows, strict=True):
        assert set(row.keys()) == expected_cols
        assert isinstance(row["setup_files_json"], str)
        assert isinstance(row["tests_files_json"], str)
        assert isinstance(row["expected_files"], list)
        assert all(isinstance(item, str) for item in row["expected_files"])
        assert json.loads(row["setup_files_json"]) == rec.setup_files
        assert json.loads(row["tests_files_json"]) == rec.tests_files


def test_arrow_pyarrow_table_roundtrip() -> None:
    pa = pytest.importorskip("pyarrow")
    repo_root = Path(__file__).resolve().parents[1]
    records = load_jsonl(repo_root / "data" / "train.jsonl")
    rows = build_training_rows(records)
    table = pa.Table.from_pylist(rows)
    assert table.num_rows == len(records)
    assert pa.types.is_string(table.schema.field("setup_files_json").type)
    assert pa.types.is_string(table.schema.field("tests_files_json").type)
    roundtripped = table.to_pylist()
    assert json.loads(roundtripped[0]["setup_files_json"]) == records[0].setup_files
    assert json.loads(roundtripped[0]["tests_files_json"]) == records[0].tests_files
