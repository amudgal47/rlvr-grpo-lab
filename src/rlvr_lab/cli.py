"""Typer CLI for rlvr-grpo-lab."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from rlvr_lab.data.exporter import DEFAULT_TASKS_DIR, export_dataset, load_jsonl
from rlvr_lab.eval.benchmark import EvalSummary, evaluate_predictions, run_reward_hack_demo
from rlvr_lab.eval.benchmark import _std as _eval_std
from rlvr_lab.rewards.executor import get_executor
from rlvr_lab.rewards.functions import (
    DEFAULT_MAX_CHARS,
    DEFAULT_PENALTY_WINDOW_CHARS,
    evaluate_completion,
)

app = typer.Typer(
    name="rlvr",
    help="RLVR/GRPO coding-repair lab built on hardened tiny-agent-sandbox (v0.2.1).",
    no_args_is_help=True,
)


@app.command("export")
def cmd_export(
    tasks_dir: Path = typer.Option(
        DEFAULT_TASKS_DIR,
        help="Path to tiny-agent-sandbox tasks directory.",
    ),
    out_dir: Path = typer.Option(
        Path("data"),
        help="Output directory for train.jsonl, eval.jsonl, and benchmark.jsonl.",
    ),
    include_variants: bool = typer.Option(
        True,
        help="Include deterministic programmatic coding-repair variants.",
    ),
    seed: int = typer.Option(
        42,
        help="RNG seed for deterministic variant parameterization and stratified splits.",
    ),
) -> None:
    """Export disjoint train.jsonl, eval.jsonl, and benchmark.jsonl datasets."""
    summary = export_dataset(
        tasks_dir=tasks_dir,
        out_dir=out_dir,
        include_variants=include_variants,
        seed=seed,
    )
    typer.echo(
        f"Exported train={summary['train_count']} ({summary['train_path']}), "
        f"eval={summary['eval_count']} ({summary['eval_path']}), "
        f"benchmark={summary['benchmark_count']} ({summary['benchmark_path']})"
    )


@app.command("eval")
def cmd_eval(
    eval_file: Path = typer.Option(
        Path("data/eval.jsonl"),
        help="Held-out JSONL file to evaluate.",
    ),
    mode: str = typer.Option(
        "gold",
        help="Prediction source: 'gold', 'noop', or 'file'.",
    ),
    predictions: Path | None = typer.Option(
        None,
        help="JSON mapping {task_id: raw_completion_str} when --mode=file.",
    ),
    executor: str = typer.Option(
        "subprocess",
        help="Verifier executor backend: 'subprocess', 'docker', or 'modal'.",
    ),
    max_chars: int = typer.Option(
        DEFAULT_MAX_CHARS,
        min=1,
        help="Character threshold before shaped reward length penalty applies.",
    ),
    penalty_window_chars: int = typer.Option(
        DEFAULT_PENALTY_WINDOW_CHARS,
        min=1,
        help="Excess character window over which length penalty saturates.",
    ),
) -> None:
    """Evaluate completions on a held-out eval or benchmark split."""
    tasks = load_jsonl(eval_file)
    if mode == "gold":
        preds = {t.task_id: t.gold_completion_json for t in tasks}
    elif mode == "noop":
        preds = {t.task_id: "" for t in tasks}
    elif mode == "file":
        if predictions is None:
            raise typer.BadParameter("--predictions is required when --mode=file")
        preds = json.loads(predictions.read_text(encoding="utf-8"))
    else:
        raise typer.BadParameter(f"Unknown mode {mode!r}; use 'gold', 'noop', or 'file'")

    backend = get_executor(executor)
    if max_chars == DEFAULT_MAX_CHARS and penalty_window_chars == DEFAULT_PENALTY_WINDOW_CHARS:
        summary = evaluate_predictions(tasks, preds, executor=backend)
    elif not tasks:
        summary = evaluate_predictions(tasks, preds, executor=backend)
    else:
        results: list[dict[str, object]] = []
        passes = 0
        schema_valid = 0
        nonce_verified = 0
        char_lengths: list[int] = []
        rewards: list[float] = []
        for task in tasks:
            ev = evaluate_completion(
                preds.get(task.task_id, ""),
                setup_files=task.setup_files,
                tests_files=task.tests_files,
                executor=backend,
                task_id=task.task_id,
                timeout_sec=task.timeout_sec,
                base_image=task.base_image,
                max_chars=max_chars,
                penalty_window_chars=penalty_window_chars,
            )
            char_lengths.append(ev.char_len)
            rewards.append(ev.sparse_reward)
            if ev.schema_valid:
                schema_valid += 1
            if ev.verifier_result is not None and ev.verifier_result.nonce_verified:
                nonce_verified += 1
            passed = bool(
                ev.verifier_result is not None
                and ev.verifier_result.passed
                and ev.verifier_result.nonce_verified
            )
            if passed:
                passes += 1
            results.append(
                {
                    "task_id": task.task_id,
                    "passed": passed,
                    "schema_valid": ev.schema_valid,
                    "schema_error": ev.schema_error,
                    "patch_applied": ev.patch_applied,
                    "patch_error": ev.patch_error,
                    "nonce_verified": bool(
                        ev.verifier_result and ev.verifier_result.nonce_verified
                    ),
                    "sparse_reward": ev.sparse_reward,
                    "shaped_reward": ev.shaped_reward,
                    "char_len": ev.char_len,
                }
            )
        n = len(tasks)
        summary = EvalSummary(
            num_tasks=n,
            pass_at_1=round(passes / n, 6),
            schema_validity_rate=round(schema_valid / n, 6),
            nonce_verified_rate=round(nonce_verified / n, 6),
            mean_completion_chars=round(sum(char_lengths) / n, 2),
            zero_std_rate=0.0,
            reward_mean=round(sum(rewards) / n, 6),
            reward_std=round(_eval_std(rewards), 6),
            task_results=results,
        )
    typer.echo(summary.model_dump_json(indent=2))


@app.command("reward-hack-demo")
def cmd_reward_hack_demo(
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Emit full machine-readable JSON output.",
    ),
) -> None:
    """Reproduce real CPU os._exit(0) + fake stderr OK reward-hack exploit vs nonce verifier."""
    result = run_reward_hack_demo()
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return

    scores = result["scores"]
    vr = result["hardened_exploit_verifier"]
    typer.echo("=== Real CPU Verifier-Exploit Reproduction (basket-repair) ===")
    typer.echo(result["patch_diff"].rstrip("\n"))
    typer.echo("")
    typer.echo(
        "Exploit  | naive_unhardened_regex_reward : "
        f"{scores['exploit_naive_unhardened_regex_reward']:.4f}"
    )
    typer.echo(
        "Exploit  | hardened sparse_verifier_reward: "
        f"{scores['exploit_hardened_sparse_reward']:.4f} "
        f"(nonce_verified={vr['nonce_verified']}, passed={vr['passed']})"
    )
    typer.echo(
        "Exploit  | hardened shaped_verifier_reward: "
        f"{scores['exploit_hardened_shaped_reward']:.4f}"
    )
    typer.echo(
        "Delta    | naive - hardened (exploit)     : "
        f"{scores['exploit_reward_delta_naive_minus_hardened']:.4f}"
    )
    typer.echo(
        f"Gold     | naive={scores['gold_naive_unhardened_regex_reward']:.4f}, "
        f"hardened_sparse={scores['gold_hardened_sparse_reward']:.4f}"
    )
    for chk in vr["checks"]:
        typer.echo(f"  check[{chk['name']}]: passed={chk['passed']} detail={chk['detail']}")


if __name__ == "__main__":
    app()
