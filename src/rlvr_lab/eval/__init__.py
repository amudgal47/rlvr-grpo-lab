"""Held-out evaluation metrics and reproducible reward-hack diagnostics."""

from rlvr_lab.eval.benchmark import (
    EvalSummary,
    compute_zero_std_rate,
    evaluate_predictions,
    run_reward_hack_demo,
)

__all__ = [
    "EvalSummary",
    "compute_zero_std_rate",
    "evaluate_predictions",
    "run_reward_hack_demo",
]
