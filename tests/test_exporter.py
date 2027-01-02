"""Tests for dataset exporter: disjoint splits, zero leakage, noop==0.0, gold==1.0."""

from __future__ import annotations

from pathlib import Path

import pytest

from rlvr_lab.data.exporter import (
    DEFAULT_TASKS_DIR,
    ExportedTask,
    _read_dir_files,
    export_dataset,
    load_jsonl,
    unified_diff_to_patch_actions,
)
from rlvr_lab.rewards.executor import HardenedSubprocessExecutor
from rlvr_lab.rewards.functions import sparse_verifier_reward


def test_export_disjoint_and_gold_passes_all(tmp_path: Path) -> None:
    expected_categories = {
        "arithmetic",
        "type_safety",
        "async",
        "serialization",
        "algorithms",
        "security",
        "filesystem",
    }
    info = export_dataset(tasks_dir=DEFAULT_TASKS_DIR, out_dir=tmp_path, seed=42)
    train_path = info["train_path"]
    eval_path = info["eval_path"]
    bench_path = info["benchmark_path"]
    assert isinstance(train_path, Path) and train_path.is_file()
    assert isinstance(eval_path, Path) and eval_path.is_file()
    assert isinstance(bench_path, Path) and bench_path.is_file()

    train = load_jsonl(train_path)
    ev = load_jsonl(eval_path)
    bench = load_jsonl(bench_path)
    assert len(train) >= 50
    assert len(ev) >= 12
    assert len(bench) >= 6

    all_tasks = [*train, *ev, *bench]
    synthetic = [t for t in all_tasks if t.source == "synthetic-variant"]
    assert len(synthetic) >= 64
    assert expected_categories.issubset({t.category for t in train})
    assert expected_categories.issubset({t.category for t in ev})
    assert expected_categories.issubset({t.category for t in bench})

    train_ids = {t.task_id for t in train}
    eval_ids = {t.task_id for t in ev}
    bench_ids = {t.task_id for t in bench}
    assert train_ids.isdisjoint(eval_ids)
    assert train_ids.isdisjoint(bench_ids)
    assert eval_ids.isdisjoint(bench_ids)
    assert len(train_ids) == len(train)
    assert len(eval_ids) == len(ev)
    assert len(bench_ids) == len(bench)
    assert {"async-retry-backoff", "log-redactor"}.issubset(eval_ids)

    executor = HardenedSubprocessExecutor()
    for task in all_tasks:
        gold = sparse_verifier_reward(
            [task.gold_completion_json],
            setup_files=task.setup_files,
            tests_files=task.tests_files,
            task_id=task.task_id,
            timeout_sec=task.timeout_sec,
            executor=executor,
        )
        assert gold == [1.0], f"Gold patch failed for {task.task_id}"

        noop = sparse_verifier_reward(
            [""],
            setup_files=task.setup_files,
            tests_files=task.tests_files,
            task_id=task.task_id,
            timeout_sec=task.timeout_sec,
            executor=executor,
        )
        assert noop == [0.0], f"Noop unexpectedly passed for {task.task_id}"


def test_export_seed_determinism_and_variation(tmp_path: Path) -> None:
    d1 = tmp_path / "s42a"
    d2 = tmp_path / "s42b"
    d3 = tmp_path / "s99"
    export_dataset(tasks_dir=DEFAULT_TASKS_DIR, out_dir=d1, seed=42)
    export_dataset(tasks_dir=DEFAULT_TASKS_DIR, out_dir=d2, seed=42)
    export_dataset(tasks_dir=DEFAULT_TASKS_DIR, out_dir=d3, seed=99)

    for fname in ("train.jsonl", "eval.jsonl", "benchmark.jsonl"):
        assert (d1 / fname).read_text(encoding="utf-8") == (d2 / fname).read_text(encoding="utf-8")

    # Different seed reshuffles stratified splits deterministically.
    assert (d1 / "benchmark.jsonl").read_text(encoding="utf-8") != (
        d3 / "benchmark.jsonl"
    ).read_text(encoding="utf-8")


def test_checked_in_data_jsonl_matches_disjoint_contract() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    train = load_jsonl(repo_root / "data" / "train.jsonl")
    ev = load_jsonl(repo_root / "data" / "eval.jsonl")
    bench = load_jsonl(repo_root / "data" / "benchmark.jsonl")
    assert len(train) >= 50
    assert len(ev) >= 12
    assert len(bench) >= 6
    train_ids = {t.task_id for t in train}
    eval_ids = {t.task_id for t in ev}
    bench_ids = {t.task_id for t in bench}
    assert train_ids.isdisjoint(eval_ids)
    assert train_ids.isdisjoint(bench_ids)
    assert eval_ids.isdisjoint(bench_ids)
    assert all(t.split == "train" for t in train)
    assert all(t.split == "eval" for t in ev)
    assert all(t.split == "benchmark" for t in bench)


def test_read_dir_files_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "outside.py"
    target.write_text("x = 1\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.py").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        _read_dir_files(root)


def test_unified_diff_parses_create_and_delete() -> None:
    pure_add = (
        "--- /dev/null\n"
        "+++ b/new_file.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+x = 1\n"
        "+y = 2\n"
    )
    add_actions = unified_diff_to_patch_actions(pure_add)
    assert len(add_actions) == 1
    assert add_actions[0].mode == "create"
    assert add_actions[0].path == "new_file.py"
    assert add_actions[0].old is None
    assert add_actions[0].new == "x = 1\ny = 2\n"

    empty_add = "--- /dev/null\n+++ b/empty.py\n"
    empty_actions = unified_diff_to_patch_actions(empty_add)
    assert len(empty_actions) == 1
    assert empty_actions[0].mode == "create"
    assert empty_actions[0].new == ""

    pure_del = (
        "--- a/old_file.py\n"
        "+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-x = 1\n"
    )
    del_actions = unified_diff_to_patch_actions(pure_del)
    assert len(del_actions) == 1
    assert del_actions[0].mode == "delete"
    assert del_actions[0].path == "old_file.py"
    assert del_actions[0].old == "x = 1\n"
    assert del_actions[0].new is None

    no_hunk_del = "--- a/gone.py\n+++ /dev/null\n"
    no_hunk_actions = unified_diff_to_patch_actions(no_hunk_del)
    assert no_hunk_actions[0].mode == "delete"
    assert no_hunk_actions[0].old is None

    with pytest.raises(ValueError, match="/dev/null"):
        unified_diff_to_patch_actions("--- /dev/null\n+++ /dev/null\n")

    with pytest.raises(ValueError, match="create"):
        unified_diff_to_patch_actions(
            "--- /dev/null\n+++ b/bad.py\n@@ -1,1 +1,1 @@\n-old\n+new\n"
        )

    with pytest.raises(ValueError, match="delete"):
        unified_diff_to_patch_actions(
            "--- a/bad.py\n+++ /dev/null\n@@ -1,1 +1,1 @@\n-old\n+new\n"
        )

    # Deleting a SQL comment starting with "-- " renders as "--- ..." inside a hunk.
    sql_diff = (
        "--- a/schema.sql\n"
        "+++ b/schema.sql\n"
        "@@ -1,3 +1,2 @@\n"
        " SELECT 1;\n"
        "--- old comment\n"
        " SELECT 2;\n"
    )
    sql_actions = unified_diff_to_patch_actions(sql_diff)
    assert len(sql_actions) == 1
    assert sql_actions[0].mode == "modify"
    assert sql_actions[0].old == "SELECT 1;\n-- old comment\nSELECT 2;\n"
    assert sql_actions[0].new == "SELECT 1;\nSELECT 2;\n"

    # Pure-insertion modify hunk must be rejected instead of silently dropped.
    with pytest.raises(ValueError, match="pure-insertion modify hunk"):
        unified_diff_to_patch_actions(
            "--- a/app.py\n+++ b/app.py\n@@ -1,0 +1,2 @@\n+x = 1\n+y = 2\n"
        )

    # Unexpected +/-/space lines outside hunks must be rejected.
    with pytest.raises(ValueError, match="outside hunk"):
        unified_diff_to_patch_actions(
            "--- a/app.py\n+++ b/app.py\n+stray\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        )

    # Truncated hunk must be rejected.
    with pytest.raises(ValueError, match="truncated diff hunk"):
        unified_diff_to_patch_actions(
            "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,1 @@\n-a\n"
        )


def test_exported_task_category_default_and_benchmark_split() -> None:
    task = ExportedTask(
        task_id="legacy",
        split="benchmark",
        source="synthetic-variant",
        prompt="p",
        setup_files={"a.py": "x = 1\n"},
        tests_files={"test_a.py": "import unittest\n"},
        expected_files=["a.py"],
        gold_completion_json='{"summary":"ok","patches":[{"path":"a.py","old":"x","new":"y"}]}',
    )
    assert task.category == "general"
    assert task.split == "benchmark"


def test_export_dataset_rejects_unknown_eval_sandbox_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown task IDs in eval_sandbox_ids"):
        export_dataset(
            tasks_dir=DEFAULT_TASKS_DIR,
            out_dir=tmp_path,
            eval_sandbox_ids=frozenset({"does-not-exist-typo"}),
        )


@pytest.mark.parametrize(
    "bad_key",
    ["", ".", "../escape.py", "/etc/passwd", "a\\b.py", "a\x00b.py", "tests/t.py"],
)
def test_exported_task_rejects_unsafe_setup_keys(bad_key: str) -> None:
    with pytest.raises(ValueError):
        ExportedTask(
            task_id="bad",
            split="train",
            source="synthetic-variant",
            prompt="p",
            setup_files={bad_key: "x = 1\n"},
            tests_files={"test_a.py": "import unittest\n"},
            expected_files=["a.py"],
            gold_completion_json='{"summary":"ok","patches":[{"path":"a.py","old":"x","new":"y"}]}',
        )


def test_load_jsonl_rejects_unsafe_tests_key(tmp_path: Path) -> None:
    bad_record = {
        "task_id": "bad",
        "split": "eval",
        "source": "synthetic-variant",
        "prompt": "p",
        "setup_files": {"a.py": "x = 1\n"},
        "tests_files": {"../evil.py": "pass\n"},
        "expected_files": ["a.py"],
        "gold_completion_json": '{"summary":"ok","patches":[{"path":"a.py","old":"x","new":"y"}]}',
    }
    p = tmp_path / "bad.jsonl"
    p.write_text(__import__("json").dumps(bad_record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_jsonl(p)
