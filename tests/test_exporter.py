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
    info = export_dataset(tasks_dir=DEFAULT_TASKS_DIR, out_dir=tmp_path)
    train_path = info["train_path"]
    eval_path = info["eval_path"]
    assert isinstance(train_path, Path) and train_path.is_file()
    assert isinstance(eval_path, Path) and eval_path.is_file()

    train = load_jsonl(train_path)
    ev = load_jsonl(eval_path)
    assert len(train) >= 6
    assert len(ev) >= 4

    train_ids = {t.task_id for t in train}
    eval_ids = {t.task_id for t in ev}
    assert train_ids.isdisjoint(eval_ids)
    assert len(train_ids) == len(train)
    assert len(eval_ids) == len(ev)

    executor = HardenedSubprocessExecutor()
    for task in [*train, *ev]:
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


def test_checked_in_data_jsonl_matches_disjoint_contract() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    train = load_jsonl(repo_root / "data" / "train.jsonl")
    ev = load_jsonl(repo_root / "data" / "eval.jsonl")
    assert {t.task_id for t in train}.isdisjoint({t.task_id for t in ev})
    assert all(t.split == "train" for t in train)
    assert all(t.split == "eval" for t in ev)


def test_read_dir_files_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "outside.py"
    target.write_text("x = 1\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.py").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        _read_dir_files(root)


def test_unified_diff_rejects_pure_addition_and_deletion() -> None:
    pure_add = (
        "--- /dev/null\n"
        "+++ b/new_file.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+x = 1\n"
        "+y = 2\n"
    )
    with pytest.raises(ValueError, match="pure-addition"):
        unified_diff_to_patch_actions(pure_add)

    pure_del = (
        "--- a/old_file.py\n"
        "+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-x = 1\n"
    )
    with pytest.raises(ValueError, match="pure-deletion"):
        unified_diff_to_patch_actions(pure_del)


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
