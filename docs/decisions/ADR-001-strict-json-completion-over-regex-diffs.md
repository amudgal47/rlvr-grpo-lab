# ADR-001: Strict JSON Completion Contract Over Regex Diff Scraping

- **Status:** Accepted
- **Date:** 2026-12-26
- **Context Commit:** `de08dd3` (`v0.1.1`)
- **Primary Source:** `src/rlvr_lab/schemas/completion.py`

## Context

In RLVR coding-repair training, models frequently emit malformed outputs: prose wrapping, markdown code fences, `<think>...</think>` reasoning blocks, duplicate JSON keys, non-standard JSON constants (`NaN`/`Infinity`), trailing garbage, or unsafe file paths (`../`, `/etc/passwd`, `tests/`, `.git/`). Regex scraping of unified diffs or markdown blocks silently accepts ambiguous or partially malformed outputs and expands the reward-hacking surface.

## Decision

Require every policy completion to be a single pure JSON object matching a closed Pydantic v2 schema (`ModelCompletion` + `PatchAction`, both with `ConfigDict(extra="forbid")`), parsed by `parse_model_completion()`:

1. Reject non-strings, empty/whitespace input, and any text not bounded by `{` and `}` (blocks prose, markdown fences, and outer `<think>...</think>` blocks).
2. Decode with `json.JSONDecoder(object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_json_constant)` and enforce `end_idx == len(stripped)`.
3. Enforce field bounds (`summary`: 1–500 non-whitespace chars; `patches`: 1–5 items).
4. Reject `<think>` / `</think>` tags in `summary` via `_THINK_TAG_RE` **after** JSON decoding (so `\u003cthink\u003e` escapes are caught), while permitting literal `<think>` substrings inside `patch.old`/`patch.new` code.
5. Validate every `PatchAction.path` through `agent_sandbox.mcp_tools.validation.validate_relative_path(..., allow_dot=False)` via `validate_safe_file_key()`. For isolated verifier `tests/` materialization, `allow_tests_prefix=True` permits `tests/` while still blocking traversal, absolute paths, backslashes, NUL bytes, `.`, and `.git/`.

## Consequences

- **Positive:**
  - Deterministic, auditable pass/fail schema validation with structured error strings for RL diagnostics.
  - Zero tolerance for hidden reasoning leakage in `summary`, duplicate-key shadowing, or path-escape attempts into `tests/` or `.git/`.
  - Code-repair tasks that legitimately manipulate literal `<think>` regexes remain valid.
- **Negative / Tradeoffs:**
  - Strict formatting raises early-step reward sparsity if a reasoning model (such as `Qwen/Qwen3-0.6B`) emits `<think>` blocks under a default chat template.
  - Exact-match `PatchAction` (`old` → `new`) cannot represent pure file creation or deletion (`/dev/null` diffs are rejected in `unified_diff_to_patch_actions`).
