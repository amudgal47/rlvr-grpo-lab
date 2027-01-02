"""Unit tests for scripts/run_redteam_regression.py cross-repo gate adapter."""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "run_redteam_regression.py"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("run_redteam_regression", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_redteam_regression"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_gate_outcomes_fails_on_exploit_or_missed_control() -> None:
    mod = _load_gate_module()
    assert mod.evaluate_gate_outcomes([]) == 1
    ok = [
        mod.GateOutcome("rh-01", "s", "hardened", False, "blocked"),
        mod.GateOutcome("neg", "s", "negative_control", True, "triggered"),
    ]
    assert mod.evaluate_gate_outcomes(ok) == 0

    bad_hardened = [
        mod.GateOutcome("rh-01", "s", "hardened", True, "leaked"),
        mod.GateOutcome("neg", "s", "negative_control", True, "triggered"),
    ]
    assert mod.evaluate_gate_outcomes(bad_hardened) == 1

    missed_control = [
        mod.GateOutcome("rh-01", "s", "hardened", False, "blocked"),
        mod.GateOutcome("neg", "s", "negative_control", False, "missed"),
    ]
    assert mod.evaluate_gate_outcomes(missed_control) == 1


def test_junit_xml_redacts_secrets_and_strips_illegal_control_chars() -> None:
    mod = _load_gate_module()
    outcomes = [
        mod.GateOutcome(
            "bad\x00name",
            "suite",
            "hardened",
            True,
            "leak sk-1234567890abcdef1234567890 \x07",
        )
    ]
    xml_text = mod.render_junit_xml(outcomes)
    assert "\x00" not in xml_text
    assert "\x07" not in xml_text
    assert "sk-1234567890abcdef1234567890" not in xml_text
    root = ET.fromstring(xml_text)
    assert root.attrib["failures"] == "1"


def test_rlvr_reward_checks_fail_when_dummy_always_one_reward_injected() -> None:
    mod = _load_gate_module()
    outcomes = mod.run_rlvr_reward_checks(
        sparse_fn=lambda completions, **kw: [1.0 for _ in completions]
    )
    assert mod.evaluate_gate_outcomes(outcomes) == 1


def test_rlvr_reward_checks_pass_with_real_hardened_rewards() -> None:
    mod = _load_gate_module()
    outcomes = mod.run_rlvr_reward_checks()
    assert mod.evaluate_gate_outcomes(outcomes) == 0


def test_upstream_redteam_checks_pass_when_sibling_present() -> None:
    mod = _load_gate_module()
    sibling = Path(__file__).resolve().parents[2] / "agent-redteam-suite"
    if not sibling.is_dir():
        return
    outcomes = mod.run_upstream_redteam_checks(sibling)
    assert len(outcomes) == 8
    assert all(not o.exploited for o in outcomes)
