"""Strict Pydantic v2 completion contract replacing fragile regex scraping."""

from __future__ import annotations

import json
import re
from typing import Any

from agent_sandbox.mcp_tools.validation import SandboxValidationError, validate_relative_path
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_THINK_TAG_RE = re.compile(r"</?think\b", re.IGNORECASE)


class PatchAction(BaseModel):
    """Single exact-match patch operation constrained to a validated relative workspace path."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    old: str = Field(min_length=1)
    new: str

    @field_validator("path")
    @classmethod
    def check_relative_path(cls, value: str) -> str:
        try:
            return validate_relative_path(value, allow_dot=False)
        except SandboxValidationError as exc:
            raise ValueError(str(exc)) from exc


class ModelCompletion(BaseModel):
    """Strict structured JSON completion emitted by the policy model."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(max_length=500)
    patches: list[PatchAction] = Field(min_length=1, max_length=5)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant forbidden: {token!r}")


def parse_model_completion(raw_text: str) -> tuple[ModelCompletion | None, str | None]:
    """Strictly parse and validate a raw model completion string.

    Rejects:
      - non-string or empty input
      - ``<think>`` / ``</think>`` reasoning-tag leakage
      - markdown code fences or prose wrapping / trailing garbage
      - duplicate JSON keys and non-standard constants (NaN/Infinity)
      - extra keys, empty/oversized summaries, invalid patch counts
      - absolute, backslash, NUL, protected (``tests/``, ``.git/``), or traversal paths
    """
    if not isinstance(raw_text, str):
        return None, "completion must be a string"

    stripped = raw_text.strip()
    if not stripped:
        return None, "completion is empty"

    if _THINK_TAG_RE.search(stripped):
        return None, "reasoning tag leakage (<think>/</think>) is forbidden"

    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None, "completion must be a pure JSON object with no prose or markdown fences"

    decoder = json.JSONDecoder(
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )
    try:
        parsed, end_idx = decoder.raw_decode(stripped)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"malformed JSON: {exc}"

    if end_idx != len(stripped):
        return None, "trailing characters after JSON object are forbidden"

    if not isinstance(parsed, dict):
        return None, "top-level JSON value must be an object"

    try:
        completion = ModelCompletion.model_validate(parsed)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ()))
        msg = first.get("msg", "validation error")
        return None, f"schema validation failed at {loc or '<root>'}: {msg}"

    return completion, None
