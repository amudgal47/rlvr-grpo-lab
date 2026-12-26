"""Unit tests for the strict Pydantic v2 ModelCompletion contract."""

from __future__ import annotations

import json

import pytest

from rlvr_lab.schemas.completion import parse_model_completion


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
