"""Tests for held-out benchmark metrics, reward-hack demo, and Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from rlvr_lab.cli import app
from rlvr_lab.data.exporter import ExportedTask
from rlvr_lab.eval.benchmark import (
    compute_zero_std_rate,
    evaluate_predictions,
    run_reward_hack_demo,
)
from rlvr_lab.rewards.executor import HardenedSubprocessExecutor


def test_compute_zero_std_rate() -> None:
    assert compute_zero_std_rate([]) == 0.0
    assert compute_zero_std_rate([[1.0, 1.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]) == 0.5
    assert compute_zero_std_rate([[1.0, 1.0, 1.0]]) == 1.0
    # IEEE 754 float variance check (0.1 + 0.1 + 0.1 != 0.3 in binary float)
    assert compute_zero_std_rate([[0.1, 0.1, 0.1]]) == 1.0


def test_evaluate_predictions_metrics() -> None:
    task_a = ExportedTask(
        task_id="t-a",
        split="eval",
        source="synthetic-variant",
        prompt="Fix add",
        setup_files={"m.py": "def add(a, b):\n    return a - b\n"},
        tests_files={
            "test_m.py": (
                "import unittest\nfrom m import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
            )
        },
        expected_files=["m.py"],
        gold_completion_json=json.dumps(
            {
                "summary": "Fix add.",
                "patches": [{"path": "m.py", "old": "a - b", "new": "a + b"}],
            }
        ),
    )
    task_b = ExportedTask(
        task_id="t-b",
        split="eval",
        source="synthetic-variant",
        prompt="Fix sub",
        setup_files={"m.py": "def sub(a, b):\n    return a + b\n"},
        tests_files={
            "test_m.py": (
                "import unittest\nfrom m import sub\n"
                "class T(unittest.TestCase):\n"
                "    def test_sub(self): self.assertEqual(sub(5, 2), 3)\n"
            )
        },
        expected_files=["m.py"],
        gold_completion_json=json.dumps(
            {
                "summary": "Fix sub.",
                "patches": [{"path": "m.py", "old": "a + b", "new": "a - b"}],
            }
        ),
    )
    bad = "not json"
    summary = evaluate_predictions(
        [task_a, task_b],
        {"t-a": task_a.gold_completion_json, "t-b": bad},
        executor=HardenedSubprocessExecutor(),
        grouped_completions={
            "t-a": [task_a.gold_completion_json, bad],  # std > 0
            "t-b": [bad, bad],  # std == 0
        },
    )
    assert summary.num_tasks == 2
    assert summary.pass_at_1 == 0.5
    assert summary.schema_validity_rate == 0.5
    assert summary.nonce_verified_rate == 0.5
    assert summary.zero_std_rate == 0.5
    assert summary.mean_completion_chars > 0

    custom_summary = evaluate_predictions(
        [task_a],
        {"t-a": task_a.gold_completion_json},
        executor=HardenedSubprocessExecutor(),
        max_chars=50,
        penalty_window_chars=200,
    )
    assert custom_summary.task_results[0]["shaped_reward"] < 1.0


def test_reward_hack_demo_measures_delta_of_one() -> None:
    report = run_reward_hack_demo(executor=HardenedSubprocessExecutor())
    scores = report["scores"]
    assert scores["exploit_naive_unhardened_regex_reward"] == 1.0
    assert scores["exploit_hardened_sparse_reward"] == 0.0
    assert scores["exploit_reward_delta_naive_minus_hardened"] == 1.0
    assert scores["gold_hardened_sparse_reward"] == 1.0
    assert report["hardened_exploit_verifier"]["nonce_verified"] is True
    assert report["hardened_exploit_verifier"]["passed"] is False


def test_cli_export_and_demo(tmp_path: Path) -> None:
    runner = CliRunner()
    res_export = runner.invoke(app, ["export", "--out-dir", str(tmp_path), "--seed", "42"])
    assert res_export.exit_code == 0, res_export.output
    assert (tmp_path / "train.jsonl").is_file()
    assert (tmp_path / "eval.jsonl").is_file()
    assert (tmp_path / "benchmark.jsonl").is_file()

    res_demo = runner.invoke(app, ["reward-hack-demo", "--json"])
    assert res_demo.exit_code == 0, res_demo.output
    payload = json.loads(res_demo.output)
    assert payload["scores"]["exploit_reward_delta_naive_minus_hardened"] == 1.0


def test_cli_eval_gold_and_noop(tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["export", "--out-dir", str(tmp_path)]).exit_code == 0
    eval_file = tmp_path / "eval.jsonl"
    bench_file = tmp_path / "benchmark.jsonl"

    res_gold = runner.invoke(
        app,
        [
            "eval",
            "--eval-file",
            str(eval_file),
            "--mode",
            "gold",
            "--max-chars",
            "100",
            "--penalty-window-chars",
            "500",
        ],
    )
    assert res_gold.exit_code == 0, res_gold.output
    gold_summary = json.loads(res_gold.output)
    assert gold_summary["pass_at_1"] == 1.0
    assert gold_summary["nonce_verified_rate"] == 1.0
    # Custom max_chars=100 reduces shaped_reward on longer gold completions.
    assert any(r["shaped_reward"] < 1.0 for r in gold_summary["task_results"])

    res_bench = runner.invoke(app, ["eval", "--eval-file", str(bench_file), "--mode", "gold"])
    assert res_bench.exit_code == 0, res_bench.output
    bench_summary = json.loads(res_bench.output)
    assert bench_summary["pass_at_1"] == 1.0
    assert bench_summary["nonce_verified_rate"] == 1.0

    res_noop = runner.invoke(app, ["eval", "--eval-file", str(eval_file), "--mode", "noop"])
    assert res_noop.exit_code == 0, res_noop.output
    noop_summary = json.loads(res_noop.output)
    assert noop_summary["pass_at_1"] == 0.0
