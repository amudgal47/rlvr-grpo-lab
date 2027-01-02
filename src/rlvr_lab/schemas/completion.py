"""Strict Pydantic v2 completion contract replacing fragile regex scraping."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import Any, Literal

from agent_sandbox.mcp_tools.validation import SandboxValidationError, validate_relative_path
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

_THINK_TAG_RE = re.compile(r"</?think\b", re.IGNORECASE)


def validate_safe_file_key(rel_path: str, *, allow_tests_prefix: bool = False) -> str:
    """Validate a relative file key used when materializing task or verifier files.

    When ``allow_tests_prefix`` is False (default), delegates directly to
    ``agent_sandbox.mcp_tools.validation.validate_relative_path(..., allow_dot=False)``.
    When True (for isolated ``tests/`` directories), still rejects non-strings, empty/``.``
    paths, NUL bytes, backslashes, absolute paths, ``..`` traversal, and ``.git/``.
    """
    if not allow_tests_prefix:
        try:
            return validate_relative_path(rel_path, allow_dot=False)
        except SandboxValidationError as exc:
            raise ValueError(str(exc)) from exc

    if not isinstance(rel_path, str):
        raise ValueError("path must be a string")
    if "\x00" in rel_path:
        raise ValueError("path must not contain NUL bytes")
    cleaned = rel_path.strip()
    if not cleaned:
        raise ValueError("non-empty relative path required")
    if "\\" in cleaned:
        raise ValueError("backslashes are forbidden in paths")
    pure = PurePosixPath(cleaned)
    if pure.is_absolute():
        raise ValueError(f"absolute path forbidden: {rel_path!r}")
    if ".." in pure.parts:
        raise ValueError(f"path traversal forbidden: {rel_path!r}")
    normalized = pure.as_posix()
    if normalized == ".":
        raise ValueError("file path required, got '.'")
    if pure.parts and pure.parts[0] == ".git":
        raise ValueError("access to protected path '.git' forbidden")
    return normalized


class PatchAction(BaseModel):
    """Single patch operation (modify/create/delete) on a validated relative workspace path."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    mode: Literal["modify", "create", "delete"] = "modify"
    old: str | None = None
    new: str | None = None

    @field_validator("path")
    @classmethod
    def check_relative_path(cls, value: str) -> str:
        try:
            return validate_relative_path(value, allow_dot=False)
        except SandboxValidationError as exc:
            raise ValueError(str(exc)) from exc

    @model_validator(mode="after")
    def check_mode_fields(self) -> PatchAction:
        if self.mode == "modify":
            if not isinstance(self.old, str) or not self.old:
                raise ValueError("modify patch requires non-empty string 'old'")
            if not isinstance(self.new, str):
                raise ValueError("modify patch requires string 'new'")
        elif self.mode == "create":
            if self.old is not None:
                raise ValueError("create patch requires 'old' to be null/omitted")
            if not isinstance(self.new, str):
                raise ValueError("create patch requires string 'new'")
        elif self.mode == "delete":
            if self.new is not None:
                raise ValueError("delete patch requires 'new' to be null/omitted")
            if self.old is not None and not self.old:
                raise ValueError("delete patch 'old' must be null or non-empty string")
        return self


class ModelCompletion(BaseModel):
    """Strict structured JSON completion emitted by the policy model."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=500)
    patches: list[PatchAction] = Field(min_length=1, max_length=5)

    @field_validator("summary")
    @classmethod
    def check_summary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("summary must not be empty or whitespace-only")
        if _THINK_TAG_RE.search(value):
            raise ValueError("reasoning tag leakage (<think>/</think>) in summary is forbidden")
        return value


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
      - ``<think>`` / ``</think>`` reasoning-tag leakage outside JSON or inside ``summary``
        (including JSON-escaped ``\\u003cthink\\u003e``; literal code in ``patch.old``/``patch.new``
        is allowed)
      - markdown code fences or prose wrapping / trailing garbage
      - duplicate JSON keys and non-standard constants (NaN/Infinity)
      - extra keys, empty/whitespace-only/oversized summaries, invalid patch counts
      - absolute, backslash, NUL, protected (``tests/``, ``.git/``), or traversal paths
    """
    if not isinstance(raw_text, str):
        return None, "completion must be a string"

    stripped = raw_text.strip()
    if not stripped:
        return None, "completion is empty"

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
