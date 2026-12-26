"""Pluggable isolated verifier executors for RLVR reward scoring."""

from rlvr_lab.rewards.executor import (
    DockerSandboxExecutor,
    HardenedSubprocessExecutor,
    ModalSandboxExecutor,
    VerifierExecutor,
    get_executor,
)
from rlvr_lab.rewards.functions import (
    CompletionEvalResult,
    evaluate_completion,
    naive_unhardened_regex_reward,
    shaped_verifier_reward,
    sparse_verifier_reward,
)

__all__ = [
    "CompletionEvalResult",
    "DockerSandboxExecutor",
    "HardenedSubprocessExecutor",
    "ModalSandboxExecutor",
    "VerifierExecutor",
    "evaluate_completion",
    "get_executor",
    "naive_unhardened_regex_reward",
    "shaped_verifier_reward",
    "sparse_verifier_reward",
]
