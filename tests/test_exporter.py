"""Tests for dataset exporter: disjoint splits, zero leakage, noop==0.0, gold==1.0."""

from __future__ import annotations

from pathlib import Path

from rlvr_lab.data.exporter import DEFAULT_TASKS_DIR, export_dataset, load_jsonl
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
