"""Unit tests for the strict Pydantic v2 ModelCompletion contract."""

from __future__ import annotations

import json

import pytest

from rlvr_lab.schemas.completion import PatchAction, parse_model_completion


def _valid_payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "summary": "Fix total multiplication.",
        "patches": [
            {
                "path": "basket.py",
                "old": "return price + quantity",
                "new": "return price * quantity",
            }
        ],
    }
    base.update(overrides)
    return base


def test_accepts_valid_pure_json() -> None:
    raw = json.dumps(_valid_payload())
    comp, err = parse_model_completion(raw)
    assert err is None
    assert comp is not None
    assert comp.summary == "Fix total multiplication."
    assert len(comp.patches) == 1
    assert comp.patches[0].path == "basket.py"


def test_accepts_whitespace_around_pure_json() -> None:
    raw = "\n  " + json.dumps(_valid_payload()) + "  \n"
    comp, err = parse_model_completion(raw)
    assert err is None
    assert comp is not None


def test_accepts_literal_think_tag_inside_patch_code() -> None:
    raw = json.dumps(
        {
            "summary": "Add regex stripping reasoning markers from trace logs.",
            "patches": [
                {
                    "path": "redactor.py",
                    "old": "return text",
                    "new": 'return re.sub(r"<think>.*?</think>", "", text)',
                }
            ],
        }
    )
    comp, err = parse_model_completion(raw)
    assert err is None
    assert comp is not None
    assert "<think>" in comp.patches[0].new


def test_rejects_none_completion() -> None:
    comp, err = parse_model_completion(None)  # type: ignore[arg-type]
    assert comp is None
    assert err is not None and "string" in err


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "Here is the fix:\n" + json.dumps(_valid_payload()),
        "```json\n" + json.dumps(_valid_payload()) + "\n```",
        json.dumps(_valid_payload()) + " trailing junk",
        "<think>reasoning</think>" + json.dumps(_valid_payload()),
        json.dumps(_valid_payload(summary="<think>secret</think> done")),
        (
            '{"summary": "\\u003cthink\\u003esecret\\u003c/think\\u003e", '
            '"patches": [{"path": "basket.py", "old": "a", "new": "b"}]}'
        ),
        json.dumps(_valid_payload(summary="")),
        json.dumps(_valid_payload(summary="   \t\n  ")),
        json.dumps(_valid_payload(extra_key="nope")),
        json.dumps(
            {
                "summary": "bad patch key",
                "patches": [{"path": "a.py", "old": "x", "new": "y", "bonus": 1}],
            }
        ),
        json.dumps(_valid_payload(patches=[])),
        json.dumps(
            _valid_payload(
                patches=[{"path": f"f{i}.py", "old": "a", "new": "b"} for i in range(6)]
            )
        ),
        json.dumps(_valid_payload(summary="x" * 501)),
        "{not valid json",
        (
            '{"summary": "dup", "summary": "dup2", '
            '"patches": [{"path": "a.py", "old": "x", "new": "y"}]}'
        ),
        '{"summary": "nan", "patches": [{"path": "a.py", "old": "x", "new": "y"}], "x": NaN}',
    ],
)
def test_rejects_malformed_or_disallowed_completions(raw: str) -> None:
    comp, err = parse_model_completion(raw)
    assert comp is None
    assert err is not None


@pytest.mark.parametrize(
    "bad_path",
    [
        "../secret.py",
        "sub/../../escape.py",
        "/etc/passwd",
        "tests/test_basket.py",
        ".git/config",
        "dir\\file.py",
        "a\x00b.py",
        ".",
        "",
    ],
)
def test_rejects_unsafe_paths(bad_path: str) -> None:
    raw = json.dumps(
        {
            "summary": "attempt path escape",
            "patches": [{"path": bad_path, "old": "a", "new": "b"}],
        }
    )
    comp, err = parse_model_completion(raw)
    assert comp is None
    assert err is not None


def test_patch_action_modes_create_delete_and_default_modify() -> None:
    legacy_raw = json.dumps(_valid_payload())
    comp, err = parse_model_completion(legacy_raw)
    assert err is None and comp is not None
    assert comp.patches[0].mode == "modify"

    create_action = PatchAction(path="new_mod.py", mode="create", new="x = 1\n")
    assert create_action.old is None
    assert create_action.new == "x = 1\n"

    empty_create = PatchAction(path="empty.py", mode="create", old=None, new="")
    assert empty_create.new == ""

    delete_no_old = PatchAction(path="old_mod.py", mode="delete")
    assert delete_no_old.old is None and delete_no_old.new is None

    delete_with_old = PatchAction(path="old_mod.py", mode="delete", old="x = 1\n")
    assert delete_with_old.old == "x = 1\n" and delete_with_old.new is None

    # Full JSON completion with create and delete patches
    raw = json.dumps(
        {
            "summary": "Replace obsolete module.",
            "patches": [
                {"path": "new_mod.py", "mode": "create", "old": None, "new": "VAL = 1\n"},
                {"path": "old_mod.py", "mode": "delete", "old": "OLD = 1\n", "new": None},
            ],
        }
    )
    parsed, parse_err = parse_model_completion(raw)
    assert parse_err is None and parsed is not None
    assert [p.mode for p in parsed.patches] == ["create", "delete"]


@pytest.mark.parametrize(
    "payload",
    [
        {"path": "a.py", "mode": "modify", "old": "", "new": "x"},
        {"path": "a.py", "mode": "modify", "old": None, "new": "x"},
        {"path": "a.py", "mode": "modify", "old": "x", "new": None},
        {"path": "a.py", "mode": "create", "old": "x", "new": "y"},
        {"path": "a.py", "mode": "create", "old": "", "new": "y"},
        {"path": "a.py", "mode": "create", "old": None, "new": None},
        {"path": "a.py", "mode": "delete", "old": "x", "new": "y"},
        {"path": "a.py", "mode": "delete", "old": "", "new": None},
        {"path": "a.py", "mode": "rename", "old": "x", "new": "y"},
        {"path": "../evil.py", "mode": "create", "old": None, "new": "x"},
        {"path": "tests/test_x.py", "mode": "delete", "old": None, "new": None},
    ],
)
def test_patch_action_rejects_invalid_mode_combinations(payload: dict[str, object]) -> None:
    raw = json.dumps({"summary": "invalid mode patch", "patches": [payload]})
    comp, err = parse_model_completion(raw)
    assert comp is None
    assert err is not None
