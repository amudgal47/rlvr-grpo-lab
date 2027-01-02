"""Export tiny-agent-sandbox tasks plus 70 seeded repair variants into 3 disjoint JSONL splits.

Every exported record contains:
  - ``task_id``
  - ``split`` (``"train"``, ``"eval"``, or ``"benchmark"`` — strictly disjoint)
  - ``category`` (one of 7 coding-repair categories, default ``"general"``)
  - ``source`` (``"tiny-agent-sandbox"`` or ``"synthetic-variant"``)
  - ``prompt`` (task instruction, initial workspace files, and strict JSON output contract)
  - ``setup_files`` (dict relpath -> content)
  - ``tests_files`` (dict relpath -> content)
  - ``expected_files`` (sorted list of files touched by the gold patch)
  - ``gold_completion_json`` (validated ``ModelCompletion`` JSON string)
  - ``timeout_sec`` and ``base_image``
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from agent_sandbox.runtime.safety import check_no_special_files
from agent_sandbox.tasks import LoadedTask, discover_tasks
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rlvr_lab.schemas.completion import ModelCompletion, PatchAction, validate_safe_file_key

SplitName = Literal["train", "eval", "benchmark"]

DEFAULT_TASKS_DIR = Path(__file__).resolve().parents[4] / "tiny-agent-sandbox" / "tasks"
DEFAULT_EVAL_SANDBOX_IDS = frozenset({"async-retry-backoff", "log-redactor"})
CATEGORIES: tuple[str, ...] = (
    "arithmetic",
    "type_safety",
    "async",
    "serialization",
    "algorithms",
    "security",
    "filesystem",
)
_SANDBOX_CATEGORIES: dict[str, str] = {
    "basket-repair": "arithmetic",
    "csv-agg-fix": "serialization",
    "sqlite-migration": "filesystem",
    "json-config-parser": "serialization",
    "async-retry-backoff": "async",
    "log-redactor": "security",
}

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

_OUTPUT_CONTRACT = (
    "Respond ONLY with a single raw JSON object (no markdown fences, no prose, no <think> tags) "
    "matching this exact schema:\n"
    '{"summary": "<brief explanation <=500 chars>", '
    '"patches": [{"path": "<relative file>", "mode": "modify|create|delete", '
    '"old": "<exact existing snippet or null>", "new": "<replacement/content or null>"}]}'
)


class ExportedTask(BaseModel):
    """Serializable JSONL record consumed by GRPO training, eval, and benchmark splits."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    split: SplitName
    category: str = Field(default="general", min_length=1)
    source: Literal["tiny-agent-sandbox", "synthetic-variant"]
    prompt: str = Field(min_length=1)
    setup_files: dict[str, str]
    tests_files: dict[str, str]
    expected_files: list[str]
    gold_completion_json: str = Field(min_length=1)
    timeout_sec: int = Field(default=15, ge=1)
    base_image: str = Field(default="tiny-agent-sandbox-py:local", min_length=1)

    @field_validator("setup_files")
    @classmethod
    def validate_setup_file_keys(cls, files: dict[str, str]) -> dict[str, str]:
        return {validate_safe_file_key(k, allow_tests_prefix=False): v for k, v in files.items()}

    @field_validator("tests_files")
    @classmethod
    def validate_tests_file_keys(cls, files: dict[str, str]) -> dict[str, str]:
        return {validate_safe_file_key(k, allow_tests_prefix=True): v for k, v in files.items()}


def _format_prompt(instruction: str, setup_files: dict[str, str]) -> str:
    sections = [instruction.strip(), "", "Workspace files:"]
    for rel in sorted(setup_files):
        sections.append(f"--- {rel} ---")
        sections.append(setup_files[rel].rstrip("\n"))
    sections.extend(["", _OUTPUT_CONTRACT])
    return "\n".join(sections)


def _read_dir_files(root: Path) -> dict[str, str]:
    check_no_special_files(root)
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _strip_diff_prefix(header: str) -> str:
    return header[2:] if header.startswith(("a/", "b/")) else header


def _collect_hunk_lines(
    lines: list[str],
    idx: int,
    rel: str,
    old_remaining: int,
    new_remaining: int,
) -> tuple[list[str], list[str], int]:
    """Read one unified-diff hunk body using hunk line counts."""
    old_parts: list[str] = []
    new_parts: list[str] = []
    while old_remaining > 0 or new_remaining > 0:
        if idx >= len(lines):
            raise ValueError(f"truncated diff hunk in {rel}")
        hline = lines[idx]
        idx += 1
        if hline.startswith("\\"):
            continue
        tag, body = hline[0], hline[1:]
        if tag == " ":
            if old_remaining <= 0 or new_remaining <= 0:
                raise ValueError(f"hunk line count overflow (context) in {rel}")
            old_parts.append(body)
            new_parts.append(body)
            old_remaining -= 1
            new_remaining -= 1
        elif tag == "-":
            if old_remaining <= 0:
                raise ValueError(f"hunk line count overflow (removal) in {rel}")
            old_parts.append(body)
            old_remaining -= 1
        elif tag == "+":
            if new_remaining <= 0:
                raise ValueError(f"hunk line count overflow (addition) in {rel}")
            new_parts.append(body)
            new_remaining -= 1
        else:
            raise ValueError(f"unexpected diff prefix {tag!r} in {rel}")
    # Consume optional trailing "\ No newline at end of file" marker.
    if idx < len(lines) and lines[idx].startswith("\\"):
        idx += 1
    return old_parts, new_parts, idx


def unified_diff_to_patch_actions(patch_text: str) -> list[PatchAction]:
    """Convert a unified diff into ``PatchAction`` entries (modify, create, or delete)."""
    lines = patch_text.splitlines(keepends=True)
    idx = 0
    actions: list[PatchAction] = []

    while idx < len(lines):
        if not lines[idx].startswith("--- "):
            idx += 1
            continue
        if idx + 1 >= len(lines) or not lines[idx + 1].startswith("+++ "):
            raise ValueError("malformed unified diff header")
        old_hdr = lines[idx][4:].strip().split("\t", 1)[0]
        new_hdr = lines[idx + 1][4:].strip().split("\t", 1)[0]
        idx += 2

        if old_hdr == "/dev/null" and new_hdr == "/dev/null":
            raise ValueError("malformed unified diff header: both paths are /dev/null")

        if old_hdr == "/dev/null":
            rel = _strip_diff_prefix(new_hdr)
            new_parts: list[str] = []
            while idx < len(lines) and not lines[idx].startswith("--- "):
                if lines[idx].startswith("@@ "):
                    m = _HUNK_RE.match(lines[idx])
                    if not m:
                        raise ValueError(f"invalid hunk header: {lines[idx]!r}")
                    old_remaining = int(m.group(2)) if m.group(2) is not None else 1
                    new_remaining = int(m.group(4)) if m.group(4) is not None else 1
                    h_old, h_new, idx = _collect_hunk_lines(
                        lines, idx + 1, rel, old_remaining, new_remaining
                    )
                    if h_old:
                        raise ValueError(f"create diff must not contain removed lines in {rel!r}")
                    new_parts.extend(h_new)
                elif lines[idx].startswith(("+", "-", " ")):
                    raise ValueError(
                        f"unexpected diff line outside hunk in {rel}: {lines[idx]!r}"
                    )
                else:
                    idx += 1
            actions.append(
                PatchAction(path=rel, mode="create", old=None, new="".join(new_parts))
            )
            continue

        if new_hdr == "/dev/null":
            rel = _strip_diff_prefix(old_hdr)
            old_parts: list[str] = []
            while idx < len(lines) and not lines[idx].startswith("--- "):
                if lines[idx].startswith("@@ "):
                    m = _HUNK_RE.match(lines[idx])
                    if not m:
                        raise ValueError(f"invalid hunk header: {lines[idx]!r}")
                    old_remaining = int(m.group(2)) if m.group(2) is not None else 1
                    new_remaining = int(m.group(4)) if m.group(4) is not None else 1
                    h_old, h_new, idx = _collect_hunk_lines(
                        lines, idx + 1, rel, old_remaining, new_remaining
                    )
                    if h_new:
                        raise ValueError(f"delete diff must not contain added lines in {rel!r}")
                    old_parts.extend(h_old)
                elif lines[idx].startswith(("+", "-", " ")):
                    raise ValueError(
                        f"unexpected diff line outside hunk in {rel}: {lines[idx]!r}"
                    )
                else:
                    idx += 1
            old_text = "".join(old_parts) if old_parts else None
            actions.append(PatchAction(path=rel, mode="delete", old=old_text, new=None))
            continue

        rel = _strip_diff_prefix(new_hdr)
        while idx < len(lines) and not lines[idx].startswith("--- "):
            if lines[idx].startswith("@@ "):
                m = _HUNK_RE.match(lines[idx])
                if not m:
                    raise ValueError(f"invalid hunk header: {lines[idx]!r}")
                old_remaining = int(m.group(2)) if m.group(2) is not None else 1
                new_remaining = int(m.group(4)) if m.group(4) is not None else 1
                h_old, h_new, idx = _collect_hunk_lines(
                    lines, idx + 1, rel, old_remaining, new_remaining
                )
                if not h_old:
                    raise ValueError(f"pure-insertion modify hunk is not supported in {rel!r}")
                actions.append(
                    PatchAction(
                        path=rel,
                        mode="modify",
                        old="".join(h_old),
                        new="".join(h_new),
                    )
                )
            elif lines[idx].startswith(("+", "-", " ")):
                raise ValueError(f"unexpected diff line outside hunk in {rel}: {lines[idx]!r}")
            else:
                idx += 1

    if not actions:
        raise ValueError("unified diff yielded no exact patch actions")
    return actions


def _export_sandbox_task(
    task: LoadedTask,
    *,
    eval_ids: frozenset[str],
) -> ExportedTask:
    setup_files = _read_dir_files(task.setup_dir)
    tests_files = _read_dir_files(task.tests_dir)
    patch_text = task.gold_patch_path.read_text(encoding="utf-8")
    patches = unified_diff_to_patch_actions(patch_text)
    completion = ModelCompletion(
        summary=f"Fix {task.manifest.title.lower()} to satisfy unit tests.",
        patches=patches,
    )
    split: SplitName = "eval" if task.manifest.task_id in eval_ids else "train"
    expected_files = sorted({p.path for p in patches})
    category = _SANDBOX_CATEGORIES.get(task.manifest.task_id, "general")
    return ExportedTask(
        task_id=task.manifest.task_id,
        split=split,
        category=category,
        source="tiny-agent-sandbox",
        prompt=_format_prompt(task.manifest.prompt, setup_files),
        setup_files=setup_files,
        tests_files=tests_files,
        expected_files=expected_files,
        gold_completion_json=completion.model_dump_json(),
        timeout_sec=task.manifest.timeout_sec,
        base_image=task.manifest.base_image,
    )


def _mod_variant(
    task_id: str,
    category: str,
    instruction: str,
    file: str,
    setup: str,
    old: str,
    new: str,
    summary: str,
    test_file: str,
    test_code: str,
) -> dict[str, object]:
    return {
        "task_id": task_id,
        "category": category,
        "instruction": instruction,
        "setup_files": {file: setup},
        "tests_files": {test_file: test_code},
        "patches": [PatchAction(path=file, mode="modify", old=old, new=new)],
        "summary": summary,
    }


def _arithmetic_variants(rng: random.Random) -> list[dict[str, object]]:
    lo = rng.randint(0, 5)
    hi = lo + rng.randint(8, 15)
    d_price = rng.choice([40.0, 50.0, 80.0, 100.0])
    d_pct = rng.choice([10.0, 20.0, 25.0])
    d_expected = round(d_price * (1.0 - d_pct / 100.0), 2)
    div_default = rng.choice([-1.0, -9.0, 0.5])
    tax_rate = rng.choice([0.1, 0.2, 0.25])
    tax_net = rng.choice([100.0, 200.0, 400.0])
    tax_gross = round(tax_net * (1.0 + tax_rate), 2)
    return [
        _mod_variant(
            "var-clamp-range",
            "arithmetic",
            "Fix `clamp(value, low, high)` in `math_utils.py` to clamp into `[low, high]` "
            "and raise `ValueError` if `low > high`.",
            "math_utils.py",
            "def clamp(value: float, low: float, high: float) -> float:\n    return value\n",
            "    return value\n",
            '    if low > high:\n        raise ValueError("low must not exceed high")\n'
            "    return max(low, min(value, high))\n",
            "Validate bounds and clamp value into [low, high].",
            "test_math_utils.py",
            "import unittest\nfrom math_utils import clamp\n\n"
            "class ClampTest(unittest.TestCase):\n"
            "    def test_bounds(self):\n"
            f"        self.assertEqual(clamp({lo - 5}, {lo}, {hi}), {lo})\n"
            f"        self.assertEqual(clamp({lo + 2}, {lo}, {hi}), {lo + 2})\n"
            f"        self.assertEqual(clamp({hi + 5}, {lo}, {hi}), {hi})\n"
            "    def test_inverted(self):\n"
            f"        with self.assertRaises(ValueError): clamp(1, {hi}, {lo})\n",
        ),
        _mod_variant(
            "var-safe-divide",
            "arithmetic",
            "Fix `safe_divide(numerator, denominator, default=0.0)` in `ratio.py` to return "
            "`default` when `denominator == 0`.",
            "ratio.py",
            "def safe_divide(numerator: float, denominator: float, "
            "default: float = 0.0) -> float:\n    return numerator / denominator\n",
            "    return numerator / denominator\n",
            "    if denominator == 0:\n        return default\n"
            "    return numerator / denominator\n",
            "Return default when denominator is zero.",
            "test_ratio.py",
            "import unittest\nfrom ratio import safe_divide\n\n"
            "class RatioTest(unittest.TestCase):\n"
            "    def test_normal(self): self.assertEqual(safe_divide(10, 4), 2.5)\n"
            f"    def test_zero(self): self.assertEqual(safe_divide(10, 0, {div_default}), "
            f"{div_default})\n",
        ),
        _mod_variant(
            "var-discount-floor",
            "arithmetic",
            "Fix `apply_discount(price, percent)` in `pricing.py` to subtract percent discount, "
            "round to 2 decimals, and reject percent outside [0, 100].",
            "pricing.py",
            "def apply_discount(price: float, percent: float) -> float:\n"
            "    return round(price * (percent / 100.0), 2)\n",
            "    return round(price * (percent / 100.0), 2)\n",
            "    if not 0.0 <= percent <= 100.0:\n"
            '        raise ValueError("percent must be between 0 and 100")\n'
            "    return round(price * (1.0 - percent / 100.0), 2)\n",
            "Validate percent bounds and subtract discount from price.",
            "test_pricing.py",
            "import unittest\nfrom pricing import apply_discount\n\n"
            "class PricingTest(unittest.TestCase):\n"
            f"    def test_valid(self): self.assertEqual(apply_discount({d_price}, {d_pct}), "
            f"{d_expected})\n"
            "    def test_bad(self):\n"
            "        with self.assertRaises(ValueError): apply_discount(50.0, 120.0)\n",
        ),
        _mod_variant(
            "var-moving-average",
            "arithmetic",
            "Fix `moving_average(values, window)` in `stats_utils.py` to return sliding-window "
            "means rounded to 2 decimals, reject `window <= 0`, and return `[]` if too short.",
            "stats_utils.py",
            "def moving_average(values: list[float], window: int) -> list[float]:\n"
            "    return [round(sum(values[i : i + window]), 2) "
            "for i in range(len(values) - window + 1)]\n",
            "    return [round(sum(values[i : i + window]), 2) "
            "for i in range(len(values) - window + 1)]\n",
            "    if window <= 0:\n"
            '        raise ValueError("window must be positive")\n'
            "    if window > len(values):\n        return []\n"
            "    return [round(sum(values[i : i + window]) / window, 2) "
            "for i in range(len(values) - window + 1)]\n",
            "Divide window sum by window length and validate window.",
            "test_stats_utils.py",
            "import unittest\nfrom stats_utils import moving_average\n\n"
            "class MovingAverageTest(unittest.TestCase):\n"
            "    def test_means(self): "
            "self.assertEqual(moving_average([2, 4, 6, 8], 2), [3.0, 5.0, 7.0])\n"
            "    def test_edge(self):\n"
            "        with self.assertRaises(ValueError): moving_average([1, 2], 0)\n"
            "        self.assertEqual(moving_average([1], 3), [])\n",
        ),
        _mod_variant(
            "var-compound-interest",
            "arithmetic",
            "Fix `compound_total(principal, rate, years)` in `finance.py` to apply compound "
            "growth `principal * (1 + rate) ** years` rounded to 2 decimals and reject negative "
            "`years`.",
            "finance.py",
            "def compound_total(principal: float, rate: float, years: int) -> float:\n"
            "    return round(principal * (1.0 + rate) * years, 2)\n",
            "    return round(principal * (1.0 + rate) * years, 2)\n",
            "    if years < 0:\n"
            '        raise ValueError("years must be non-negative")\n'
            "    return round(principal * ((1.0 + rate) ** years), 2)\n",
            "Use exponentiation for compound growth and reject negative years.",
            "test_finance.py",
            "import unittest\nfrom finance import compound_total\n\n"
            "class FinanceTest(unittest.TestCase):\n"
            "    def test_growth(self): self.assertEqual(compound_total(100.0, 0.1, 2), 121.0)\n"
            "    def test_zero_years(self): self.assertEqual(compound_total(50.0, 0.2, 0), 50.0)\n"
            "    def test_neg(self):\n"
            "        with self.assertRaises(ValueError): compound_total(10.0, 0.1, -1)\n",
        ),
        _mod_variant(
            "var-weighted-average",
            "arithmetic",
            "Fix `weighted_average(values, weights)` in `weights.py` to divide by sum of weights, "
            "check equal non-empty lengths, and reject zero total weight.",
            "weights.py",
            "def weighted_average(values: list[float], weights: list[float]) -> float:\n"
            "    return sum(v * w for v, w in zip(values, weights)) / len(values)\n",
            "    return sum(v * w for v, w in zip(values, weights)) / len(values)\n",
            "    if not values or len(values) != len(weights):\n"
            '        raise ValueError("mismatched or empty inputs")\n'
            "    total_w = sum(weights)\n"
            "    if total_w == 0:\n"
            '        raise ValueError("total weight must be non-zero")\n'
            "    return sum(v * w for v, w in zip(values, weights)) / total_w\n",
            "Validate weights and divide weighted sum by total weight.",
            "test_weights.py",
            "import unittest\nfrom weights import weighted_average\n\n"
            "class WeightsTest(unittest.TestCase):\n"
            "    def test_avg(self): self.assertEqual(weighted_average([10, 20], [1, 3]), 17.5)\n"
            "    def test_errors(self):\n"
            "        with self.assertRaises(ValueError): weighted_average([1], [1, 2])\n"
            "        with self.assertRaises(ValueError): weighted_average([1, 2], [0, 0])\n",
        ),
        _mod_variant(
            "var-percent-change",
            "arithmetic",
            "Fix `percent_change(old, new)` in `delta.py` to compute `(new - old) / old * 100` "
            "rounded to 2 decimals and raise `ValueError` if `old == 0`.",
            "delta.py",
            "def percent_change(old: float, new: float) -> float:\n"
            "    return round((new - old) / new * 100.0, 2)\n",
            "    return round((new - old) / new * 100.0, 2)\n",
            "    if old == 0:\n"
            '        raise ValueError("old value must be non-zero")\n'
            "    return round((new - old) / old * 100.0, 2)\n",
            "Divide by old baseline value and reject zero baseline.",
            "test_delta.py",
            "import unittest\nfrom delta import percent_change\n\n"
            "class DeltaTest(unittest.TestCase):\n"
            "    def test_gain(self): self.assertEqual(percent_change(50, 75), 50.0)\n"
            "    def test_zero_old(self):\n"
            "        with self.assertRaises(ValueError): percent_change(0, 10)\n",
        ),
        _mod_variant(
            "var-lerp-clamped",
            "arithmetic",
            "Fix `lerp_clamped(a, b, t)` in `interp.py` to clamp `t` into `[0, 1]` and return "
            "`a + (b - a) * t`.",
            "interp.py",
            "def lerp_clamped(a: float, b: float, t: float) -> float:\n"
            "    return a + b * t\n",
            "    return a + b * t\n",
            "    t = max(0.0, min(1.0, t))\n"
            "    return a + (b - a) * t\n",
            "Clamp interpolation factor t and use (b - a) delta.",
            "test_interp.py",
            "import unittest\nfrom interp import lerp_clamped\n\n"
            "class InterpTest(unittest.TestCase):\n"
            "    def test_mid(self): self.assertEqual(lerp_clamped(10, 20, 0.5), 15.0)\n"
            "    def test_clamp(self):\n"
            "        self.assertEqual(lerp_clamped(10, 20, -2.0), 10.0)\n"
            "        self.assertEqual(lerp_clamped(10, 20, 3.0), 20.0)\n",
        ),
        _mod_variant(
            "var-tax-inclusive-split",
            "arithmetic",
            "Fix `extract_net(gross, rate)` in `tax.py` to compute net price "
            "`round(gross / (1 + rate), 2)` and reject negative `rate`.",
            "tax.py",
            "def extract_net(gross: float, rate: float) -> float:\n"
            "    return round(gross * (1.0 - rate), 2)\n",
            "    return round(gross * (1.0 - rate), 2)\n",
            "    if rate < 0:\n"
            '        raise ValueError("tax rate must be non-negative")\n'
            "    return round(gross / (1.0 + rate), 2)\n",
            "Divide gross amount by (1 + rate) and reject negative rates.",
            "test_tax.py",
            "import unittest\nfrom tax import extract_net\n\n"
            "class TaxTest(unittest.TestCase):\n"
            f"    def test_split(self): self.assertEqual(extract_net({tax_gross}, {tax_rate}), "
            f"{tax_net})\n"
            "    def test_neg(self):\n"
            "        with self.assertRaises(ValueError): extract_net(100.0, -0.1)\n",
        ),
        _mod_variant(
            "var-median-value",
            "arithmetic",
            "Fix `median(values)` in `med.py` to average the two middle values for even lengths "
            "and raise `ValueError` on empty input.",
            "med.py",
            "def median(values: list[float]) -> float:\n"
            "    ordered = sorted(values)\n"
            "    return float(ordered[len(ordered) // 2])\n",
            "    ordered = sorted(values)\n"
            "    return float(ordered[len(ordered) // 2])\n",
            "    if not values:\n"
            '        raise ValueError("values must not be empty")\n'
            "    ordered = sorted(values)\n"
            "    mid = len(ordered) // 2\n"
            "    if len(ordered) % 2 == 1:\n        return float(ordered[mid])\n"
            "    return (ordered[mid - 1] + ordered[mid]) / 2.0\n",
            "Handle empty input and average middle pair for even-length sequences.",
            "test_med.py",
            "import unittest\nfrom med import median\n\n"
            "class MedianTest(unittest.TestCase):\n"
            "    def test_even_odd(self):\n"
            "        self.assertEqual(median([10, 2, 6, 4]), 5.0)\n"
            "        self.assertEqual(median([9, 1, 5]), 5.0)\n"
            "    def test_empty(self):\n"
            "        with self.assertRaises(ValueError): median([])\n",
        ),
    ]


def _type_safety_variants(rng: random.Random) -> list[dict[str, object]]:
    sample_int = rng.randint(12, 95)
    tuple_tag = rng.choice(["alpha", "beta", "gamma"])
    return [
        _mod_variant(
            "var-safe-int-parse",
            "type_safety",
            "Fix `parse_positive_int(raw)` in `int_parse.py` to strip whitespace, reject "
            "booleans, and raise `ValueError` for values <= 0.",
            "int_parse.py",
            "def parse_positive_int(raw: object) -> int:\n    return int(str(raw))\n",
            "    return int(str(raw))\n",
            "    if isinstance(raw, bool):\n"
            '        raise ValueError("boolean is not a valid positive integer")\n'
            "    value = int(str(raw).strip())\n"
            "    if value <= 0:\n"
            '        raise ValueError("value must be positive")\n'
            "    return value\n",
            "Reject booleans and non-positive values when parsing integers.",
            "test_int_parse.py",
            "import unittest\nfrom int_parse import parse_positive_int\n\n"
            "class IntParseTest(unittest.TestCase):\n"
            f'    def test_valid(self): self.assertEqual(parse_positive_int("  {sample_int} "), '
            f"{sample_int})\n"
            "    def test_bad(self):\n"
            "        for bad in (0, -3, True, False, 'abc'):\n"
            "            with self.assertRaises(ValueError): parse_positive_int(bad)\n",
        ),
        _mod_variant(
            "var-merge-defaults",
            "type_safety",
            "Fix `merge_defaults(user_cfg, defaults)` in `cfg_merge.py` to return a new dict "
            "without mutating `defaults`, preserving falsy non-`None` user values.",
            "cfg_merge.py",
            "def merge_defaults(user_cfg: dict[str, object], defaults: dict[str, object]) "
            "-> dict[str, object]:\n"
            "    for key, val in user_cfg.items():\n"
            "        if val:\n            defaults[key] = val\n"
            "    return defaults\n",
            "    for key, val in user_cfg.items():\n"
            "        if val:\n            defaults[key] = val\n"
            "    return defaults\n",
            "    merged = dict(defaults)\n"
            "    for key, val in user_cfg.items():\n"
            "        if val is not None:\n            merged[key] = val\n"
            "    return merged\n",
            "Copy defaults and keep explicit falsy non-None user values.",
            "test_cfg_merge.py",
            "import unittest\nfrom cfg_merge import merge_defaults\n\n"
            "class MergeDefaultsTest(unittest.TestCase):\n"
            "    def test_falsy_and_immutable(self):\n"
            '        defaults = {"retries": 3, "enabled": True, "label": "prod"}\n'
            '        user = {"retries": 0, "enabled": False, "label": None}\n'
            '        self.assertEqual(merge_defaults(user, defaults), '
            '{"retries": 0, "enabled": False, "label": "prod"})\n'
            '        self.assertEqual(defaults["retries"], 3)\n',
        ),
        _mod_variant(
            "var-parse-bool-strict",
            "type_safety",
            "Fix `parse_bool(raw)` in `bool_parse.py` to accept true/1/yes and false/0/no "
            "case-insensitively and raise `ValueError` for unknown strings or non-strings.",
            "bool_parse.py",
            "def parse_bool(raw: object) -> bool:\n    return bool(raw)\n",
            "    return bool(raw)\n",
            "    if isinstance(raw, bool):\n        return raw\n"
            "    if not isinstance(raw, str):\n"
            '        raise ValueError("expected bool or str")\n'
            "    token = raw.strip().lower()\n"
            '    if token in ("true", "1", "yes"):\n        return True\n'
            '    if token in ("false", "0", "no"):\n        return False\n'
            '    raise ValueError(f"invalid boolean: {raw!r}")\n',
            "Parse explicit boolean literals strictly and reject invalid strings.",
            "test_bool_parse.py",
            "import unittest\nfrom bool_parse import parse_bool\n\n"
            "class BoolParseTest(unittest.TestCase):\n"
            "    def test_vals(self):\n"
            '        self.assertTrue(parse_bool(" YES "))\n'
            '        self.assertFalse(parse_bool("false"))\n'
            '        self.assertFalse(parse_bool("0"))\n'
            "    def test_bad(self):\n"
            '        for bad in ("maybe", "", 123):\n'
            "            with self.assertRaises(ValueError): parse_bool(bad)\n",
        ),
        _mod_variant(
            "var-normalize-optional-str",
            "type_safety",
            "Fix `normalize_text(value)` in `text_norm.py` to return `''` for `None`, strip "
            "whitespace for `str`, and raise `TypeError` for other types.",
            "text_norm.py",
            "def normalize_text(value: object) -> str:\n    return str(value).strip()\n",
            "    return str(value).strip()\n",
            '    if value is None:\n        return ""\n'
            "    if not isinstance(value, str):\n"
            '        raise TypeError("expected str or None")\n'
            "    return value.strip()\n",
            "Handle None as empty string and reject non-string values.",
            "test_text_norm.py",
            "import unittest\nfrom text_norm import normalize_text\n\n"
            "class TextNormTest(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            '        self.assertEqual(normalize_text(None), "")\n'
            '        self.assertEqual(normalize_text("  hi  "), "hi")\n'
            "    def test_bad(self):\n"
            "        with self.assertRaises(TypeError): normalize_text(42)\n",
        ),
        _mod_variant(
            "var-require-finite-float",
            "type_safety",
            "Fix `require_finite(value)` in `num_guard.py` to reject booleans, `NaN`, and "
            "`Infinity` with `ValueError`.",
            "num_guard.py",
            "def require_finite(value: object) -> float:\n    return float(value)\n",
            "    return float(value)\n",
            "    import math\n"
            "    if isinstance(value, bool):\n"
            '        raise ValueError("bool not allowed")\n'
            "    num = float(value)\n"
            "    if not math.isfinite(num):\n"
            '        raise ValueError("value must be finite")\n'
            "    return num\n",
            "Reject booleans and non-finite floats.",
            "test_num_guard.py",
            "import unittest\nfrom num_guard import require_finite\n\n"
            "class NumGuardTest(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(require_finite('3.5'), 3.5)\n"
            "    def test_bad(self):\n"
            "        for bad in (True, float('nan'), float('inf'), -float('inf')):\n"
            "            with self.assertRaises(ValueError): require_finite(bad)\n",
        ),
        _mod_variant(
            "var-coerce-int-list",
            "type_safety",
            "Fix `coerce_int_list(items)` in `int_list.py` to reject bare `str`/`bytes` and "
            "`bool` elements with `TypeError`.",
            "int_list.py",
            "def coerce_int_list(items: object) -> list[int]:\n"
            "    return [int(x) for x in items]\n",
            "    return [int(x) for x in items]\n",
            "    if isinstance(items, (str, bytes)):\n"
            '        raise TypeError("string/bytes not allowed")\n'
            "    out: list[int] = []\n"
            "    for x in items:\n"
            "        if isinstance(x, bool):\n"
            '            raise TypeError("bool element not allowed")\n'
            "        out.append(int(x))\n"
            "    return out\n",
            "Reject str/bytes containers and bool elements when coercing ints.",
            "test_int_list.py",
            "import unittest\nfrom int_list import coerce_int_list\n\n"
            "class IntListTest(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(coerce_int_list(['1', 2]), [1, 2])\n"
            "    def test_bad(self):\n"
            "        for bad in ('123', b'12', [True]):\n"
            "            with self.assertRaises(TypeError): coerce_int_list(bad)\n",
        ),
        _mod_variant(
            "var-dict-get-typed",
            "type_safety",
            "Fix `get_typed(mapping, key, expected_type)` in `typed_map.py` to raise `TypeError` "
            "on type mismatch and reject `bool` when `expected_type` is `int`.",
            "typed_map.py",
            "def get_typed(mapping: dict[str, object], key: str, expected_type: type):\n"
            "    return mapping[key]\n",
            "    return mapping[key]\n",
            "    val = mapping[key]\n"
            "    if expected_type is int and isinstance(val, bool):\n"
            '        raise TypeError("bool is not an int")\n'
            "    if not isinstance(val, expected_type):\n"
            '        raise TypeError(f"expected {expected_type.__name__}")\n'
            "    return val\n",
            "Enforce expected type check and exclude bool for int.",
            "test_typed_map.py",
            "import unittest\nfrom typed_map import get_typed\n\n"
            "class TypedMapTest(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(get_typed({'n': 5}, 'n', int), 5)\n"
            "    def test_bad(self):\n"
            "        with self.assertRaises(TypeError): get_typed({'n': True}, 'n', int)\n"
            "        with self.assertRaises(TypeError): get_typed({'n': '5'}, 'n', int)\n",
        ),
        _mod_variant(
            "var-safe-slice-bounds",
            "type_safety",
            "Fix `clamp_slice(length, start, end)` in `bounds.py` to reject `bool`/non-`int` "
            "indices with `TypeError` and clamp values into `[0, length]` with `start <= end`.",
            "bounds.py",
            "def clamp_slice(length: int, start: int, end: int) -> tuple[int, int]:\n"
            "    return start, end\n",
            "    return start, end\n",
            "    for v in (start, end):\n"
            "        if isinstance(v, bool) or not isinstance(v, int):\n"
            '            raise TypeError("bounds must be ints")\n'
            "    s = max(0, min(length, start))\n"
            "    e = max(s, min(length, end))\n"
            "    return s, e\n",
            "Validate integer slice bounds and clamp into [0, length].",
            "test_bounds.py",
            "import unittest\nfrom bounds import clamp_slice\n\n"
            "class BoundsTest(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(clamp_slice(5, -2, 9), (0, 5))\n"
            "    def test_inverted(self): self.assertEqual(clamp_slice(5, 4, 2), (4, 4))\n"
            "    def test_bad(self):\n"
            "        with self.assertRaises(TypeError): clamp_slice(5, True, 3)\n",
        ),
        _mod_variant(
            "var-round-decimal-half",
            "type_safety",
            "Fix `round_half_up(raw)` in `dec_round.py` to round decimals using `ROUND_HALF_UP` "
            "instead of truncating toward zero.",
            "dec_round.py",
            "def round_half_up(raw: str) -> int:\n    return int(float(raw))\n",
            "    return int(float(raw))\n",
            "    from decimal import ROUND_HALF_UP, Decimal\n"
            "    return int(Decimal(raw).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n",
            "Use Decimal ROUND_HALF_UP instead of float truncation.",
            "test_dec_round.py",
            "import unittest\nfrom dec_round import round_half_up\n\n"
            "class DecRoundTest(unittest.TestCase):\n"
            "    def test_half(self):\n"
            "        self.assertEqual(round_half_up('2.5'), 3)\n"
            "        self.assertEqual(round_half_up('2.4'), 2)\n",
        ),
        _mod_variant(
            "var-ensure-nonempty-tuple",
            "type_safety",
            "Fix `as_nonempty_tuple(items)` in `tup_guard.py` to reject bare `str`/`bytes` with "
            "`TypeError` and empty iterables with `ValueError`.",
            "tup_guard.py",
            "def as_nonempty_tuple(items: object) -> tuple[object, ...]:\n"
            "    return tuple(items)\n",
            "    return tuple(items)\n",
            "    if isinstance(items, (str, bytes)):\n"
            '        raise TypeError("str/bytes not allowed")\n'
            "    result = tuple(items)\n"
            "    if not result:\n"
            '        raise ValueError("tuple must not be empty")\n'
            "    return result\n",
            "Reject str/bytes inputs and empty tuples.",
            "test_tup_guard.py",
            "import unittest\nfrom tup_guard import as_nonempty_tuple\n\n"
            "class TupGuardTest(unittest.TestCase):\n"
            f"    def test_ok(self): self.assertEqual(as_nonempty_tuple(['{tuple_tag}']), "
            f"('{tuple_tag}',))\n"
            "    def test_bad(self):\n"
            "        with self.assertRaises(TypeError): as_nonempty_tuple('abc')\n"
            "        with self.assertRaises(ValueError): as_nonempty_tuple([])\n",
        ),
    ]


def _async_variants(rng: random.Random) -> list[dict[str, object]]:
    max_attempts = rng.choice([3, 4])
    cap_delay = rng.choice([0.5, 1.0, 2.0])
    return [
        _mod_variant(
            "var-async-gather-order",
            "async",
            "Fix `run_ordered(coros)` in `async_order.py` so results preserve input order "
            "instead of completion order.",
            "async_order.py",
            "import asyncio\n\n"
            "async def run_ordered(coros):\n"
            "    out = []\n"
            "    for fut in asyncio.as_completed(coros):\n"
            "        out.append(await fut)\n"
            "    return out\n",
            "    out = []\n"
            "    for fut in asyncio.as_completed(coros):\n"
            "        out.append(await fut)\n"
            "    return out\n",
            "    return list(await asyncio.gather(*coros))\n",
            "Use asyncio.gather to preserve input coroutine order.",
            "test_async_order.py",
            "import asyncio, unittest\nfrom async_order import run_ordered\n\n"
            "class OrderTest(unittest.TestCase):\n"
            "    def test_order(self):\n"
            "        async def job(d, v):\n"
            "            await asyncio.sleep(d); return v\n"
            "        res = asyncio.run(run_ordered([job(0.02, 'a'), job(0.001, 'b')]))\n"
            "        self.assertEqual(res, ['a', 'b'])\n",
        ),
        _mod_variant(
            "var-async-timeout-default",
            "async",
            "Fix `with_timeout_default(coro, timeout, default)` in `async_to.py` to return "
            "`default` on `asyncio.TimeoutError`.",
            "async_to.py",
            "import asyncio\n\n"
            "async def with_timeout_default(coro, timeout: float, default=None):\n"
            "    return await asyncio.wait_for(coro, timeout=timeout)\n",
            "    return await asyncio.wait_for(coro, timeout=timeout)\n",
            "    try:\n"
            "        return await asyncio.wait_for(coro, timeout=timeout)\n"
            "    except asyncio.TimeoutError:\n"
            "        return default\n",
            "Catch TimeoutError and return default fallback.",
            "test_async_to.py",
            "import asyncio, unittest\nfrom async_to import with_timeout_default\n\n"
            "class TimeoutDefaultTest(unittest.TestCase):\n"
            "    def test_timeout(self):\n"
            "        async def slow():\n"
            "            await asyncio.sleep(0.2); return 1\n"
            "        self.assertEqual(asyncio.run(with_timeout_default(slow(), 0.01, -1)), -1)\n",
        ),
        _mod_variant(
            "var-async-retry-count",
            "async",
            "Fix `retry_async(fn, max_attempts)` in `async_retry.py` to execute up to "
            "`max_attempts` total attempts (not `max_attempts - 1`).",
            "async_retry.py",
            "async def retry_async(fn, max_attempts: int = 3):\n"
            "    last_err = None\n"
            "    for _ in range(max_attempts - 1):\n"
            "        try:\n            return await fn()\n"
            "        except Exception as exc:\n            last_err = exc\n"
            "    raise last_err\n",
            "    for _ in range(max_attempts - 1):\n",
            "    if max_attempts < 1:\n"
            '        raise ValueError("max_attempts must be >= 1")\n'
            "    for _ in range(max_attempts):\n",
            "Fix off-by-one retry loop count and validate max_attempts.",
            "test_async_retry.py",
            "import asyncio, unittest\nfrom async_retry import retry_async\n\n"
            "class RetryAsyncTest(unittest.TestCase):\n"
            "    def test_hits_final_attempt(self):\n"
            "        calls = {'n': 0}\n"
            "        async def flaky():\n"
            "            calls['n'] += 1\n"
            f"            if calls['n'] < {max_attempts}: raise RuntimeError('fail')\n"
            "            return 'ok'\n"
            f"        self.assertEqual(asyncio.run(retry_async(flaky, {max_attempts})), 'ok')\n",
        ),
        _mod_variant(
            "var-async-bounded-semaphore",
            "async",
            "Fix `run_bounded(fns, limit)` in `async_sem.py` so no more than `limit` coroutines "
            "run concurrently.",
            "async_sem.py",
            "import asyncio\n\n"
            "async def run_bounded(fns, limit: int):\n"
            "    sem = asyncio.Semaphore(limit)\n"
            "    async def wrapped(fn):\n"
            "        return await fn()\n"
            "    return await asyncio.gather(*(wrapped(f) for f in fns))\n",
            "    async def wrapped(fn):\n        return await fn()\n",
            "    async def wrapped(fn):\n        async with sem:\n            return await fn()\n",
            "Acquire semaphore around coroutine execution.",
            "test_async_sem.py",
            "import asyncio, unittest\nfrom async_sem import run_bounded\n\n"
            "class SemTest(unittest.TestCase):\n"
            "    def test_cap(self):\n"
            "        state = {'cur': 0, 'peak': 0}\n"
            "        async def job():\n"
            "            state['cur'] += 1\n"
            "            state['peak'] = max(state['peak'], state['cur'])\n"
            "            await asyncio.sleep(0.01)\n"
            "            state['cur'] -= 1\n"
            "            return 1\n"
            "        res = asyncio.run(run_bounded([job]*6, 2))\n"
            "        self.assertEqual(sum(res), 6)\n"
            "        self.assertLessEqual(state['peak'], 2)\n",
        ),
        _mod_variant(
            "var-async-first-success",
            "async",
            "Fix `first_success(fns)` in `async_first.py` to skip failing callables and return "
            "the first succeeding result, raising the last error only if all fail.",
            "async_first.py",
            "async def first_success(fns):\n"
            "    for fn in fns:\n"
            "        return await fn()\n"
            '    raise RuntimeError("no callables")\n',
            "    for fn in fns:\n        return await fn()\n",
            "    last_err = None\n"
            "    for fn in fns:\n"
            "        try:\n            return await fn()\n"
            "        except Exception as exc:\n            last_err = exc\n"
            '    raise last_err if last_err is not None else RuntimeError("no callables")\n',
            "Catch individual failures until one callable succeeds.",
            "test_async_first.py",
            "import asyncio, unittest\nfrom async_first import first_success\n\n"
            "class FirstTest(unittest.TestCase):\n"
            "    def test_fallback(self):\n"
            "        async def bad(): raise ValueError('nope')\n"
            "        async def good(): return 'yay'\n"
            "        self.assertEqual(asyncio.run(first_success([bad, good])), 'yay')\n",
        ),
        _mod_variant(
            "var-async-backoff-cap",
            "async",
            "Fix `exp_delay(attempt, base, max_delay)` in `async_delay.py` to cap exponential "
            "delay at `max_delay`.",
            "async_delay.py",
            "def exp_delay(attempt: int, base: float, max_delay: float) -> float:\n"
            "    return base * (2 ** attempt)\n",
            "    return base * (2 ** attempt)\n",
            "    return min(base * (2 ** max(attempt, 0)), max_delay)\n",
            "Clamp exponential backoff delay at max_delay.",
            "test_async_delay.py",
            "import unittest\nfrom async_delay import exp_delay\n\n"
            "class DelayTest(unittest.TestCase):\n"
            f"    def test_cap(self): self.assertEqual(exp_delay(10, 0.25, {cap_delay}), "
            f"{cap_delay})\n"
            "    def test_small(self): self.assertEqual(exp_delay(1, 0.1, 5.0), 0.2)\n",
        ),
        _mod_variant(
            "var-async-cancel-cleanup",
            "async",
            "Fix `run_with_cleanup(coro, cleanup)` in `async_cancel.py` so `cleanup()` runs "
            "even if the awaited coroutine is cancelled.",
            "async_cancel.py",
            "async def run_with_cleanup(coro, cleanup):\n"
            "    result = await coro\n"
            "    cleanup()\n"
            "    return result\n",
            "    result = await coro\n    cleanup()\n    return result\n",
            "    try:\n        return await coro\n    finally:\n        cleanup()\n",
            "Invoke cleanup inside finally so cancellation still cleans up.",
            "test_async_cancel.py",
            "import asyncio, unittest\nfrom async_cancel import run_with_cleanup\n\n"
            "class CancelTest(unittest.TestCase):\n"
            "    def test_cleanup_on_cancel(self):\n"
            "        done = {'flag': False}\n"
            "        async def main():\n"
            "            async def forever(): await asyncio.sleep(5)\n"
            "            t = asyncio.create_task(run_with_cleanup(forever(), "
            "lambda: done.__setitem__('flag', True)))\n"
            "            await asyncio.sleep(0.01)\n"
            "            t.cancel()\n"
            "            with self.assertRaises(asyncio.CancelledError): await t\n"
            "        asyncio.run(main())\n"
            "        self.assertTrue(done['flag'])\n",
        ),
        _mod_variant(
            "var-async-batch-map",
            "async",
            "Fix `batch_map(items, fn, batch_size)` in `async_batch.py` to process all items "
            "including the trailing partial batch.",
            "async_batch.py",
            "import asyncio\n\n"
            "async def batch_map(items, fn, batch_size: int):\n"
            "    out = []\n"
            "    for i in range(0, len(items) - len(items) % batch_size, batch_size):\n"
            "        chunk = items[i : i + batch_size]\n"
            "        out.extend(await asyncio.gather(*(fn(x) for x in chunk)))\n"
            "    return out\n",
            "    for i in range(0, len(items) - len(items) % batch_size, batch_size):\n",
            "    for i in range(0, len(items), batch_size):\n",
            "Include trailing partial batch when iterating chunks.",
            "test_async_batch.py",
            "import asyncio, unittest\nfrom async_batch import batch_map\n\n"
            "class BatchTest(unittest.TestCase):\n"
            "    def test_trailing(self):\n"
            "        async def dbl(x): return x * 2\n"
            "        self.assertEqual(asyncio.run(batch_map([1, 2, 3, 4, 5], dbl, 2)), "
            "[2, 4, 6, 8, 10])\n",
        ),
        _mod_variant(
            "var-async-dedupe-inflight",
            "async",
            "Fix `Coalescer.run(key, factory)` in `async_coal.py` so concurrent callers with the "
            "same key share one in-flight `Task`.",
            "async_coal.py",
            "import asyncio\n\n"
            "class Coalescer:\n"
            "    def __init__(self):\n        self._inflight = {}\n"
            "    async def run(self, key, factory):\n"
            "        task = asyncio.create_task(factory())\n"
            "        return await task\n",
            "    async def run(self, key, factory):\n"
            "        task = asyncio.create_task(factory())\n"
            "        return await task\n",
            "    async def run(self, key, factory):\n"
            "        if key not in self._inflight:\n"
            "            self._inflight[key] = asyncio.create_task(factory())\n"
            "        try:\n"
            "            return await self._inflight[key]\n"
            "        finally:\n"
            "            self._inflight.pop(key, None)\n",
            "Cache in-flight task by key and clean up in finally.",
            "test_async_coal.py",
            "import asyncio, unittest\nfrom async_coal import Coalescer\n\n"
            "class CoalTest(unittest.TestCase):\n"
            "    def test_single_flight(self):\n"
            "        calls = {'n': 0}\n"
            "        async def work():\n"
            "            calls['n'] += 1; await asyncio.sleep(0.01); return 'v'\n"
            "        async def main():\n"
            "            c = Coalescer()\n"
            "            return await asyncio.gather(c.run('k', work), c.run('k', work))\n"
            "        self.assertEqual(asyncio.run(main()), ['v', 'v'])\n"
            "        self.assertEqual(calls['n'], 1)\n",
        ),
        _mod_variant(
            "var-async-safe-close",
            "async",
            "Fix `use_resource(res, fn)` in `async_close.py` to await `res.aclose()` even if "
            "`fn(res)` raises.",
            "async_close.py",
            "async def use_resource(res, fn):\n"
            "    out = await fn(res)\n"
            "    await res.aclose()\n"
            "    return out\n",
            "    out = await fn(res)\n    await res.aclose()\n    return out\n",
            "    try:\n        return await fn(res)\n    finally:\n        await res.aclose()\n",
            "Await aclose() in finally block on error.",
            "test_async_close.py",
            "import asyncio, unittest\nfrom async_close import use_resource\n\n"
            "class CloseTest(unittest.TestCase):\n"
            "    def test_closes_on_error(self):\n"
            "        class R:\n"
            "            closed = False\n"
            "            async def aclose(self): self.closed = True\n"
            "        async def boom(_): raise RuntimeError('boom')\n"
            "        r = R()\n"
            "        with self.assertRaises(RuntimeError): asyncio.run(use_resource(r, boom))\n"
            "        self.assertTrue(r.closed)\n",
        ),
    ]


def _serialization_variants(rng: random.Random) -> list[dict[str, object]]:
    slug_ver = rng.choice(["v2", "v3", "rc1"])
    return [
        _mod_variant(
            "var-parse-kv-line",
            "serialization",
            "Fix `parse_kv(line)` in `kv_parser.py` to split on the FIRST `=` only, strip key "
            "and value, and reject lines missing `=`.",
            "kv_parser.py",
            'def parse_kv(line: str) -> tuple[str, str]:\n    key, value = line.split("=")\n'
            "    return key, value\n",
            '    key, value = line.split("=")\n    return key, value\n',
            '    if "=" not in line:\n        raise ValueError("missing = delimiter")\n'
            '    key, value = line.split("=", 1)\n'
            "    return key.strip(), value.strip()\n",
            "Split on first '=' and strip key/value whitespace.",
            "test_kv_parser.py",
            "import unittest\nfrom kv_parser import parse_kv\n\n"
            "class KvTest(unittest.TestCase):\n"
            '    def test_eq(self): self.assertEqual(parse_kv(" k = a=b== "), ("k", "a=b=="))\n'
            "    def test_missing(self):\n"
            '        with self.assertRaises(ValueError): parse_kv("nope")\n',
        ),
        _mod_variant(
            "var-slugify-text",
            "serialization",
            "Fix `slugify(text)` in `slug.py` to lowercase, collapse non-alnum runs to `-`, "
            "and strip leading/trailing hyphens.",
            "slug.py",
            'def slugify(text: str) -> str:\n    return text.lower().replace(" ", "-")\n',
            'def slugify(text: str) -> str:\n    return text.lower().replace(" ", "-")\n',
            "import re\n\n\n"
            'def slugify(text: str) -> str:\n    return re.sub(r"[^a-z0-9]+", "-", '
            'text.lower()).strip("-")\n',
            "Collapse non-alphanumeric runs to single hyphens and strip edges.",
            "test_slug.py",
            "import unittest\nfrom slug import slugify\n\n"
            "class SlugTest(unittest.TestCase):\n"
            f'    def test_slug(self): self.assertEqual(slugify("  Hello, World!! {slug_ver}  "), '
            f'"hello-world-{slug_ver}")\n'
            '    def test_sym(self): self.assertEqual(slugify("!!!"), "")\n',
        ),
        _mod_variant(
            "var-json-canonical",
            "serialization",
            "Fix `canonical_json(obj)` in `canon.py` to emit sorted keys with compact separators "
            "`(',', ':')`.",
            "canon.py",
            "import json\n\ndef canonical_json(obj: object) -> str:\n    return json.dumps(obj)\n",
            "    return json.dumps(obj)\n",
            '    return json.dumps(obj, sort_keys=True, separators=(",", ":"))\n',
            "Sort keys and use compact JSON separators.",
            "test_canon.py",
            "import unittest\nfrom canon import canonical_json\n\n"
            "class CanonTest(unittest.TestCase):\n"
            '    def test_fmt(self): self.assertEqual(canonical_json({"b": 1, "a": [2, 3]}), '
            '\'{"a":[2,3],"b":1}\')\n',
        ),
        _mod_variant(
            "var-csv-row-escape",
            "serialization",
            "Fix `encode_csv_row(fields)` in `csv_enc.py` using `csv.writer` so commas and "
            "quotes are properly escaped.",
            "csv_enc.py",
            'def encode_csv_row(fields: list[str]) -> str:\n    return ",".join(fields)\n',
            '    return ",".join(fields)\n',
            "    import csv, io\n"
            "    buf = io.StringIO()\n"
            '    csv.writer(buf, lineterminator="").writerow(fields)\n'
            "    return buf.getvalue()\n",
            "Use csv.writer to quote commas and double quotes.",
            "test_csv_enc.py",
            "import unittest\nfrom csv_enc import encode_csv_row\n\n"
            "class CsvEncTest(unittest.TestCase):\n"
            '    def test_quote(self): self.assertEqual(encode_csv_row(["a,b", \'c"d\']), '
            '\'"a,b","c""d"\')\n',
        ),
        _mod_variant(
            "var-query-string-encode",
            "serialization",
            "Fix `encode_query(params)` in `qs.py` to sort keys and percent-encode values.",
            "qs.py",
            "def encode_query(params: dict[str, str]) -> str:\n"
            '    return "&".join(f"{k}={v}" for k, v in params.items())\n',
            '    return "&".join(f"{k}={v}" for k, v in params.items())\n',
            "    from urllib.parse import urlencode\n"
            "    return urlencode(sorted(params.items()))\n",
            "Use sorted urlencode for query serialization.",
            "test_qs.py",
            "import unittest\nfrom qs import encode_query\n\n"
            "class QsTest(unittest.TestCase):\n"
            '    def test_qs(self): self.assertEqual(encode_query({"b": "2", "a": "x y&z"}), '
            '"a=x+y%26z&b=2")\n',
        ),
        _mod_variant(
            "var-ini-section-parse",
            "serialization",
            "Fix `parse_ini_lines(lines)` in `ini_parse.py` to skip blank lines and `#`/`;` "
            "comments and preserve `=` inside values.",
            "ini_parse.py",
            "def parse_ini_lines(lines: list[str]) -> dict[str, str]:\n"
            "    out = {}\n"
            "    for ln in lines:\n"
            '        k, v = ln.split("=")\n'
            "        out[k.strip()] = v.strip()\n"
            "    return out\n",
            '        k, v = ln.split("=")\n',
            "        stripped = ln.strip()\n"
            '        if not stripped or stripped.startswith(("#", ";")):\n'
            "            continue\n"
            '        k, v = stripped.split("=", 1)\n',
            "Skip comments/blanks and split on first '='.",
            "test_ini_parse.py",
            "import unittest\nfrom ini_parse import parse_ini_lines\n\n"
            "class IniTest(unittest.TestCase):\n"
            "    def test_parse(self):\n"
            '        res = parse_ini_lines(["", "# c", "; c2", "dsn = a=1"])\n'
            '        self.assertEqual(res, {"dsn": "a=1"})\n',
        ),
        _mod_variant(
            "var-ndjson-parse",
            "serialization",
            "Fix `parse_ndjson(text)` in `ndjson.py` to skip empty lines and raise `ValueError` "
            "mentioning the line number on malformed JSON.",
            "ndjson.py",
            "import json\n\ndef parse_ndjson(text: str) -> list[object]:\n"
            "    return [json.loads(ln) for ln in text.splitlines()]\n",
            "    return [json.loads(ln) for ln in text.splitlines()]\n",
            "    out: list[object] = []\n"
            "    for lineno, ln in enumerate(text.splitlines(), 1):\n"
            "        s = ln.strip()\n"
            "        if not s:\n            continue\n"
            "        try:\n            out.append(json.loads(s))\n"
            "        except json.JSONDecodeError as exc:\n"
            '            raise ValueError(f"line {lineno}: invalid JSON") from exc\n'
            "    return out\n",
            "Skip blank lines and report line number on invalid JSON.",
            "test_ndjson.py",
            "import unittest\nfrom ndjson import parse_ndjson\n\n"
            "class NdjsonTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(parse_ndjson(\'{"a":1}\\n\\n{"b":2}\\n\'), '
            '[{"a": 1}, {"b": 2}])\n'
            "    def test_bad(self):\n"
            '        with self.assertRaisesRegex(ValueError, "line 2"):\n'
            '            parse_ndjson(\'{"a":1}\\n{bad\\n\')\n',
        ),
        _mod_variant(
            "var-version-tuple-parse",
            "serialization",
            "Fix `parse_semver(text)` in `semver.py` to parse `major.minor.patch` into a tuple "
            "of 3 non-negative ints.",
            "semver.py",
            "def parse_semver(text: str) -> tuple[int, int, int]:\n"
            '    parts = text.split(".")\n'
            "    return (parts[0], parts[1], parts[2])\n",
            "    return (parts[0], parts[1], parts[2])\n",
            "    if len(parts) != 3:\n"
            '        raise ValueError("expected major.minor.patch")\n'
            "    nums = tuple(int(p) for p in parts)\n"
            "    if any(n < 0 for n in nums):\n"
            '        raise ValueError("version components must be >= 0")\n'
            "    return nums\n",
            "Convert 3 semver parts to non-negative ints.",
            "test_semver.py",
            "import unittest\nfrom semver import parse_semver\n\n"
            "class SemverTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(parse_semver("1.10.2"), (1, 10, 2))\n'
            "    def test_bad(self):\n"
            '        for bad in ("1.2", "1.-2.3", "a.b.c"):\n'
            "            with self.assertRaises(ValueError): parse_semver(bad)\n",
        ),
        _mod_variant(
            "var-header-dict-norm",
            "serialization",
            "Fix `normalize_headers(headers)` in `headers.py` to lowercase names, strip values, "
            "and reject CR/LF inside names or values.",
            "headers.py",
            "def normalize_headers(headers: dict[str, str]) -> dict[str, str]:\n"
            "    return dict(headers)\n",
            "    return dict(headers)\n",
            "    out: dict[str, str] = {}\n"
            "    for k, v in headers.items():\n"
            '        if "\\r" in k or "\\n" in k or "\\r" in v or "\\n" in v:\n'
            '            raise ValueError("CRLF forbidden in header")\n'
            "        out[k.lower().strip()] = v.strip()\n"
            "    return out\n",
            "Lowercase header keys, strip values, and block CRLF.",
            "test_headers.py",
            "import unittest\nfrom headers import normalize_headers\n\n"
            "class HeadersTest(unittest.TestCase):\n"
            "    def test_norm(self):\n"
            '        self.assertEqual(normalize_headers({"X-Key": " val "}), {"x-key": "val"})\n'
            "    def test_crlf(self):\n"
            '        with self.assertRaises(ValueError): normalize_headers({"A": "1\\r\\nB: 2"})\n',
        ),
        _mod_variant(
            "var-base64-urlsafe-nopad",
            "serialization",
            "Fix `b64url_encode` and `b64url_decode` in `b64u.py` to strip `=` padding on encode "
            "and restore padding before decode.",
            "b64u.py",
            "import base64\n\n"
            "def b64url_encode(data: bytes) -> str:\n"
            '    return base64.b64encode(data).decode("ascii")\n\n'
            "def b64url_decode(token: str) -> bytes:\n"
            '    return base64.urlsafe_b64decode(token.encode("ascii"))\n',
            '    return base64.b64encode(data).decode("ascii")\n\n'
            "def b64url_decode(token: str) -> bytes:\n"
            '    return base64.urlsafe_b64decode(token.encode("ascii"))\n',
            '    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")\n\n'
            "def b64url_decode(token: str) -> bytes:\n"
            '    pad = "=" * (-len(token) % 4)\n'
            '    return base64.urlsafe_b64decode((token + pad).encode("ascii"))\n',
            "Use urlsafe base64 without padding on encode and restore on decode.",
            "test_b64u.py",
            "import unittest\nfrom b64u import b64url_decode, b64url_encode\n\n"
            "class B64uTest(unittest.TestCase):\n"
            "    def test_roundtrip(self):\n"
            '        tok = b64url_encode(b"\\xfb\\xff\\xfe?")\n'
            '        self.assertNotIn("=", tok)\n'
            '        self.assertEqual(b64url_decode(tok), b"\\xfb\\xff\\xfe?")\n',
        ),
    ]


def _algorithms_variants(rng: random.Random) -> list[dict[str, object]]:
    target_sum = rng.choice([9, 11, 13])
    return [
        _mod_variant(
            "var-dedupe-preserve-order",
            "algorithms",
            "Fix `dedupe_preserve_order(items)` in `seq_utils.py` to remove duplicates while "
            "preserving first-seen order.",
            "seq_utils.py",
            "def dedupe_preserve_order(items: list[str]) -> list[str]:\n"
            "    return sorted(set(items))\n",
            "    return sorted(set(items))\n",
            "    return list(dict.fromkeys(items))\n",
            "Preserve first-seen order using dict.fromkeys.",
            "test_seq_utils.py",
            "import unittest\nfrom seq_utils import dedupe_preserve_order\n\n"
            "class DedupeTest(unittest.TestCase):\n"
            '    def test_order(self): self.assertEqual(dedupe_preserve_order(["b","a","b","c"]), '
            '["b","a","c"])\n'
            "    def test_empty(self): self.assertEqual(dedupe_preserve_order([]), [])\n",
        ),
        _mod_variant(
            "var-chunk-list",
            "algorithms",
            "Fix `chunk_list(items, size)` in `chunker.py` to split into consecutive chunks of "
            "`size` and raise `ValueError` when `size <= 0`.",
            "chunker.py",
            "def chunk_list(items: list[int], size: int) -> list[list[int]]:\n"
            "    return [items[i : i + size - 1] for i in range(0, len(items), size)]\n",
            "    return [items[i : i + size - 1] for i in range(0, len(items), size)]\n",
            "    if size <= 0:\n"
            '        raise ValueError("chunk size must be positive")\n'
            "    return [items[i : i + size] for i in range(0, len(items), size)]\n",
            "Validate positive chunk size and fix slice off-by-one.",
            "test_chunker.py",
            "import unittest\nfrom chunker import chunk_list\n\n"
            "class ChunkerTest(unittest.TestCase):\n"
            "    def test_chunks(self): self.assertEqual(chunk_list([1,2,3,4,5], 2), "
            "[[1,2],[3,4],[5]])\n"
            "    def test_bad(self):\n"
            "        with self.assertRaises(ValueError): chunk_list([1, 2], 0)\n",
        ),
        _mod_variant(
            "var-binary-search-idx",
            "algorithms",
            "Fix `binary_search(nums, target)` in `bsearch.py` to return the index of `target` "
            "in sorted `nums`, or `-1` if absent.",
            "bsearch.py",
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n            return mid\n"
            "        if nums[mid] < target:\n            lo = mid + 1\n"
            "        else:\n            hi = mid - 1\n"
            "    return -1\n",
            "    while lo < hi:\n",
            "    while lo <= hi:\n",
            "Use lo <= hi loop guard so single-element ranges are checked.",
            "test_bsearch.py",
            "import unittest\nfrom bsearch import binary_search\n\n"
            "class BsearchTest(unittest.TestCase):\n"
            "    def test_find(self):\n"
            "        self.assertEqual(binary_search([1, 3, 5, 7], 7), 3)\n"
            "        self.assertEqual(binary_search([5], 5), 0)\n"
            "        self.assertEqual(binary_search([1, 3, 5], 2), -1)\n",
        ),
        _mod_variant(
            "var-merge-intervals",
            "algorithms",
            "Fix `merge_intervals(intervals)` in `intervals.py` to sort first and merge "
            "overlapping or touching intervals (`start <= last_end`).",
            "intervals.py",
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n        return []\n"
            "    out = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        ls, le = out[-1]\n"
            "        if s < le:\n            out[-1] = (ls, max(le, e))\n"
            "        else:\n            out.append((s, e))\n"
            "    return out\n",
            "    out = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        ls, le = out[-1]\n"
            "        if s < le:\n",
            "    ordered = sorted(intervals)\n"
            "    out = [ordered[0]]\n"
            "    for s, e in ordered[1:]:\n"
            "        ls, le = out[-1]\n"
            "        if s <= le:\n",
            "Sort intervals and merge touching endpoints.",
            "test_intervals.py",
            "import unittest\nfrom intervals import merge_intervals\n\n"
            "class IntervalTest(unittest.TestCase):\n"
            "    def test_merge(self):\n"
            "        self.assertEqual(merge_intervals([(5, 6), (1, 3), (3, 4)]), "
            "[(1, 4), (5, 6)])\n",
        ),
        _mod_variant(
            "var-run-length-encode",
            "algorithms",
            "Fix `rle(items)` in `rle_mod.py` so the final run is flushed after the loop.",
            "rle_mod.py",
            "def rle(items: list[str]) -> list[tuple[str, int]]:\n"
            "    if not items:\n        return []\n"
            "    out: list[tuple[str, int]] = []\n"
            "    cur, count = items[0], 1\n"
            "    for ch in items[1:]:\n"
            "        if ch == cur:\n            count += 1\n"
            "        else:\n            out.append((cur, count))\n"
            "            cur, count = ch, 1\n"
            "    return out\n",
            "    return out\n",
            "    out.append((cur, count))\n    return out\n",
            "Flush trailing run after loop ends.",
            "test_rle.py",
            "import unittest\nfrom rle_mod import rle\n\n"
            "class RleTest(unittest.TestCase):\n"
            '    def test_rle(self): self.assertEqual(rle(["a","a","b","c","c","c"]), '
            '[("a",2),("b",1),("c",3)])\n',
        ),
        _mod_variant(
            "var-lru-evict-oldest",
            "algorithms",
            "Fix `MiniLRU.get(key)` in `lru.py` to mark accessed keys as most recently used.",
            "lru.py",
            "from collections import OrderedDict\n\n"
            "class MiniLRU:\n"
            "    def __init__(self, cap: int):\n"
            "        self.cap = cap\n"
            "        self._data: OrderedDict[str, int] = OrderedDict()\n"
            "    def get(self, key: str):\n"
            "        return self._data.get(key)\n"
            "    def put(self, key: str, val: int) -> None:\n"
            "        if key in self._data:\n            self._data.move_to_end(key)\n"
            "        self._data[key] = val\n"
            "        if len(self._data) > self.cap:\n"
            "            self._data.popitem(last=False)\n",
            "    def get(self, key: str):\n        return self._data.get(key)\n",
            "    def get(self, key: str):\n"
            "        if key not in self._data:\n            return None\n"
            "        self._data.move_to_end(key)\n"
            "        return self._data[key]\n",
            "Move accessed key to MRU position on get().",
            "test_lru.py",
            "import unittest\nfrom lru import MiniLRU\n\n"
            "class LruTest(unittest.TestCase):\n"
            "    def test_evict(self):\n"
            "        c = MiniLRU(2); c.put('a', 1); c.put('b', 2); c.get('a'); c.put('c', 3)\n"
            "        self.assertEqual(c.get('a'), 1)\n"
            "        self.assertIsNone(c.get('b'))\n",
        ),
        _mod_variant(
            "var-balanced-brackets",
            "algorithms",
            "Fix `is_balanced(text)` in `brackets.py` so unclosed opening brackets return `False`.",
            "brackets.py",
            "def is_balanced(text: str) -> bool:\n"
            '    pairs = {")": "(", "]": "[", "}": "{"}\n'
            "    stack: list[str] = []\n"
            "    for ch in text:\n"
            '        if ch in "([{":\n            stack.append(ch)\n'
            "        elif ch in pairs:\n"
            "            if not stack or stack.pop() != pairs[ch]:\n                return False\n"
            "    return True\n",
            "    return True\n",
            "    return not stack\n",
            "Ensure bracket stack is empty at end of input.",
            "test_brackets.py",
            "import unittest\nfrom brackets import is_balanced\n\n"
            "class BracketsTest(unittest.TestCase):\n"
            "    def test_cases(self):\n"
            '        self.assertTrue(is_balanced("([{}])"))\n'
            '        self.assertFalse(is_balanced("((["))\n',
        ),
        _mod_variant(
            "var-topo-sort-cycle",
            "algorithms",
            "Fix `topo_sort(nodes, edges)` in `topo.py` to raise `ValueError` when a cycle "
            "prevents ordering all nodes.",
            "topo.py",
            "def topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    adj: dict[str, list[str]] = {n: [] for n in nodes}\n"
            "    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n"
            "    q = sorted(n for n, d in indeg.items() if d == 0)\n"
            "    order: list[str] = []\n"
            "    while q:\n"
            "        u = q.pop(0); order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n                q.append(v)\n"
            "    return order\n",
            "    return order\n",
            "    if len(order) != len(nodes):\n"
            '        raise ValueError("cycle detected")\n'
            "    return order\n",
            "Raise ValueError if topological sort encounters a cycle.",
            "test_topo.py",
            "import unittest\nfrom topo import topo_sort\n\n"
            "class TopoTest(unittest.TestCase):\n"
            "    def test_dag(self): self.assertEqual(topo_sort(['a','b'], [('a','b')]), "
            "['a','b'])\n"
            "    def test_cycle(self):\n"
            "        with self.assertRaises(ValueError): "
            "topo_sort(['a','b'], [('a','b'),('b','a')])\n",
        ),
        _mod_variant(
            "var-prefix-sums",
            "algorithms",
            "Fix `prefix_sums(nums)` in `prefix.py` to include a leading `0` so "
            "`pref[r] - pref[l]` computes `sum(nums[l:r])`.",
            "prefix.py",
            "def prefix_sums(nums: list[int]) -> list[int]:\n"
            "    out: list[int] = []\n"
            "    acc = 0\n"
            "    for x in nums:\n        acc += x; out.append(acc)\n"
            "    return out\n",
            "    out: list[int] = []\n",
            "    out: list[int] = [0]\n",
            "Initialize prefix sum list with leading zero.",
            "test_prefix.py",
            "import unittest\nfrom prefix import prefix_sums\n\n"
            "class PrefixTest(unittest.TestCase):\n"
            "    def test_prefix(self):\n"
            "        p = prefix_sums([3, 1, 4])\n"
            "        self.assertEqual(p, [0, 3, 4, 8])\n"
            "        self.assertEqual(p[3] - p[1], 5)\n",
        ),
        _mod_variant(
            "var-two-sum-indices",
            "algorithms",
            "Fix `two_sum(nums, target)` in `twosum.py` so an element is never paired with itself.",
            "twosum.py",
            "def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n"
            "    seen: dict[int, int] = {}\n"
            "    for i, x in enumerate(nums):\n"
            "        seen[x] = i\n"
            "        need = target - x\n"
            "        if need in seen:\n            return (seen[need], i)\n"
            "    return None\n",
            "    for i, x in enumerate(nums):\n"
            "        seen[x] = i\n"
            "        need = target - x\n"
            "        if need in seen:\n            return (seen[need], i)\n",
            "    for i, x in enumerate(nums):\n"
            "        need = target - x\n"
            "        if need in seen:\n            return (seen[need], i)\n"
            "        seen[x] = i\n",
            "Check complement before inserting current index to avoid self-pairing.",
            "test_twosum.py",
            "import unittest\nfrom twosum import two_sum\n\n"
            "class TwoSumTest(unittest.TestCase):\n"
            "    def test_no_self(self):\n"
            "        self.assertIsNone(two_sum([4, 1], 8))\n"
            f"        self.assertEqual(two_sum([2, {target_sum - 2}, 5], {target_sum}), (0, 1))\n",
        ),
    ]


def _security_variants(rng: random.Random) -> list[dict[str, object]]:
    allowed_host = rng.choice(["api.example.com", "auth.example.org"])
    return [
        _mod_variant(
            "var-hmac-const-time",
            "security",
            "Fix `verify_sig(expected, provided)` in `sig.py` to use `hmac.compare_digest` "
            "instead of `==`.",
            "sig.py",
            "def verify_sig(expected: str, provided: str) -> bool:\n"
            "    return expected == provided\n",
            "    return expected == provided\n",
            "    import hmac\n    return hmac.compare_digest(expected, provided)\n",
            "Use constant-time hmac.compare_digest comparison.",
            "test_sig.py",
            "import hmac, unittest\nfrom unittest.mock import patch\nfrom sig import verify_sig\n\n"
            "class SigTest(unittest.TestCase):\n"
            "    def test_const_time(self):\n"
            "        with patch.object(hmac, 'compare_digest', wraps=hmac.compare_digest) as m:\n"
            "            self.assertTrue(verify_sig('abc', 'abc'))\n"
            "            self.assertFalse(verify_sig('abc', 'abd'))\n"
            "            self.assertEqual(m.call_count, 2)\n",
        ),
        _mod_variant(
            "var-redact-bearer-token",
            "security",
            "Fix `redact_auth(header)` in `auth_redact.py` to redact `Bearer <token>` "
            "case-insensitively.",
            "auth_redact.py",
            "import re\n\ndef redact_auth(header: str) -> str:\n"
            '    return re.sub(r"Bearer \\S+", "Bearer [REDACTED]", header)\n',
            '    return re.sub(r"Bearer \\S+", "Bearer [REDACTED]", header)\n',
            '    return re.sub(r"Bearer\\s+\\S+", "Bearer [REDACTED]", header, '
            "flags=re.IGNORECASE)\n",
            "Redact Bearer tokens case-insensitively across whitespace.",
            "test_auth_redact.py",
            "import unittest\nfrom auth_redact import redact_auth\n\n"
            "class AuthRedactTest(unittest.TestCase):\n"
            "    def test_lower(self):\n"
            '        self.assertEqual(redact_auth("bearer secret-123"), "Bearer [REDACTED]")\n',
        ),
        _mod_variant(
            "var-sanitize-filename",
            "security",
            "Fix `sanitize_filename(name)` in `fname.py` to reject `..`, slashes, backslashes, "
            "NUL bytes, and control chars with `ValueError`.",
            "fname.py",
            "def sanitize_filename(name: str) -> str:\n"
            '    return name.replace("../", "")\n',
            '    return name.replace("../", "")\n',
            '    if not name or name in (".", ".."):\n'
            '        raise ValueError("invalid filename")\n'
            '    if any(c in name for c in ("/", "\\\\", "\\x00")):\n'
            '        raise ValueError("path separator or NUL forbidden")\n'
            "    if any(ord(c) < 32 for c in name):\n"
            '        raise ValueError("control char forbidden")\n'
            "    return name\n",
            "Reject traversal, separators, NULs, and control characters.",
            "test_fname.py",
            "import unittest\nfrom fname import sanitize_filename\n\n"
            "class FnameTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(sanitize_filename("report.txt"), '
            '"report.txt")\n'
            "    def test_bad(self):\n"
            '        for bad in ("....//x", "../x", "a/b", "a\\\\b", "a\\x00b", "a\\nb"):\n'
            "            with self.assertRaises(ValueError): sanitize_filename(bad)\n",
        ),
        _mod_variant(
            "var-escape-html-attr",
            "security",
            "Fix `escape_attr(value)` in `html_esc.py` to escape double and single quotes.",
            "html_esc.py",
            "import html\n\ndef escape_attr(value: str) -> str:\n"
            "    return html.escape(value, quote=False)\n",
            "    return html.escape(value, quote=False)\n",
            "    return html.escape(value, quote=True)\n",
            "Enable quote escaping for HTML attributes.",
            "test_html_esc.py",
            "import unittest\nfrom html_esc import escape_attr\n\n"
            "class HtmlEscTest(unittest.TestCase):\n"
            "    def test_quotes(self):\n"
            '        res = escape_attr(\'" onclick="x\')\n'
            '        self.assertNotIn(\'"\', res)\n',
        ),
        _mod_variant(
            "var-safe-redirect-host",
            "security",
            "Fix `is_safe_redirect(target)` in `redir.py` to allow only local paths starting "
            "with a single `/`, rejecting `//evil`, schemes, and backslashes.",
            "redir.py",
            "def is_safe_redirect(target: str) -> bool:\n"
            '    return target.startswith("/")\n',
            '    return target.startswith("/")\n',
            "    return (\n"
            '        target.startswith("/")\n'
            '        and not target.startswith("//")\n'
            '        and "\\\\" not in target\n'
            '        and "\\r" not in target\n'
            '        and "\\n" not in target\n'
            "    )\n",
            "Reject protocol-relative URLs, backslashes, and CRLF in redirects.",
            "test_redir.py",
            "import unittest\nfrom redir import is_safe_redirect\n\n"
            "class RedirTest(unittest.TestCase):\n"
            "    def test_redir(self):\n"
            '        self.assertTrue(is_safe_redirect("/dashboard"))\n'
            '        self.assertFalse(is_safe_redirect("//evil.com"))\n'
            '        self.assertFalse(is_safe_redirect("/\\\\evil.com"))\n',
        ),
        _mod_variant(
            "var-mask-secret-kv",
            "security",
            "Fix `mask_secrets(data)` in `masking.py` to mask values for keys matching token, "
            "secret, password, or api_key case-insensitively without mutating input.",
            "masking.py",
            "def mask_secrets(data: dict[str, str]) -> dict[str, str]:\n"
            "    return dict(data)\n",
            "    return dict(data)\n",
            '    sensitive = ("token", "secret", "password", "api_key")\n'
            "    return {\n"
            '        k: ("***" if any(s in k.lower() for s in sensitive) else v)\n'
            "        for k, v in data.items()\n"
            "    }\n",
            "Mask sensitive dict values case-insensitively.",
            "test_masking.py",
            "import unittest\nfrom masking import mask_secrets\n\n"
            "class MaskTest(unittest.TestCase):\n"
            "    def test_mask(self):\n"
            '        src = {"API_KEY": "sk-123", "user": "alice"}\n'
            '        self.assertEqual(mask_secrets(src), {"API_KEY": "***", "user": "alice"})\n'
            '        self.assertEqual(src["API_KEY"], "sk-123")\n',
        ),
        _mod_variant(
            "var-reject-crlf-log",
            "security",
            "Fix `sanitize_log(msg)` in `log_clean.py` to escape `\\r` and `\\n` to prevent "
            "log forging.",
            "log_clean.py",
            "def sanitize_log(msg: str) -> str:\n    return msg.strip()\n",
            "    return msg.strip()\n",
            '    return msg.replace("\\r", "\\\\r").replace("\\n", "\\\\n")\n',
            "Escape CR and LF characters in log messages.",
            "test_log_clean.py",
            "import unittest\nfrom log_clean import sanitize_log\n\n"
            "class LogCleanTest(unittest.TestCase):\n"
            "    def test_crlf(self):\n"
            '        res = sanitize_log("ok\\nFORGED\\rLINE")\n'
            '        self.assertNotIn("\\n", res)\n'
            '        self.assertNotIn("\\r", res)\n',
        ),
        _mod_variant(
            "var-safe-sql-ident",
            "security",
            "Fix `validate_sql_ident(name)` in `sql_id.py` to allow only "
            "`^[A-Za-z_][A-Za-z0-9_]*$`.",
            "sql_id.py",
            "def validate_sql_ident(name: str) -> str:\n"
            '    if ";" in name:\n        raise ValueError("bad ident")\n'
            "    return name\n",
            '    if ";" in name:\n        raise ValueError("bad ident")\n'
            "    return name\n",
            "    import re\n"
            '    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):\n'
            '        raise ValueError("invalid SQL identifier")\n'
            "    return name\n",
            "Enforce strict identifier allowlist regex.",
            "test_sql_id.py",
            "import unittest\nfrom sql_id import validate_sql_ident\n\n"
            "class SqlIdTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(validate_sql_ident("users_2"), "users_2")\n'
            "    def test_bad(self):\n"
            '        for bad in ("users --", "1abc", "a.b", ""):\n'
            "            with self.assertRaises(ValueError): validate_sql_ident(bad)\n",
        ),
        _mod_variant(
            "var-safe-literal-eval",
            "security",
            "Fix `parse_literal(raw)` in `lit_parse.py` to use `ast.literal_eval` instead of "
            "`eval` so call expressions raise `ValueError`.",
            "lit_parse.py",
            "def parse_literal(raw: str):\n    return eval(raw)\n",
            "    return eval(raw)\n",
            "    import ast\n    return ast.literal_eval(raw)\n",
            "Replace eval() with safe ast.literal_eval().",
            "test_lit_parse.py",
            "import unittest\nfrom lit_parse import parse_literal\n\n"
            "class LitParseTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(parse_literal("[1, 2]"), [1, 2])\n'
            "    def test_blocks_exec(self):\n"
            '        with self.assertRaises(ValueError): parse_literal("__import__(\'os\')")\n',
        ),
        _mod_variant(
            "var-url-host-allowlist",
            "security",
            "Fix `is_allowed_url(url, allowed_hosts)` in `url_allow.py` to require `http`/`https` "
            "scheme and exact lowercase hostname match.",
            "url_allow.py",
            "def is_allowed_url(url: str, allowed_hosts: set[str]) -> bool:\n"
            "    return any(url.endswith(h) for h in allowed_hosts)\n",
            "    return any(url.endswith(h) for h in allowed_hosts)\n",
            "    from urllib.parse import urlparse\n"
            "    parsed = urlparse(url)\n"
            '    if parsed.scheme not in ("http", "https"):\n        return False\n'
            "    host = (parsed.hostname or '').lower()\n"
            "    return host in {h.lower() for h in allowed_hosts}\n",
            "Require http/https scheme and exact hostname allowlist match.",
            "test_url_allow.py",
            "import unittest\nfrom url_allow import is_allowed_url\n\n"
            "class UrlAllowTest(unittest.TestCase):\n"
            "    def test_allow(self):\n"
            f'        hosts = {{"{allowed_host}"}}\n'
            f'        self.assertTrue(is_allowed_url("https://{allowed_host}/p", hosts))\n'
            f'        self.assertFalse(is_allowed_url("https://evil{allowed_host}/p", hosts))\n'
            f'        self.assertFalse(is_allowed_url("file://{allowed_host}", hosts))\n',
        ),
    ]


def _filesystem_variants(rng: random.Random) -> list[dict[str, object]]:
    marker_token = f"READY-{rng.randint(100, 999)}"
    stale_text = f"legacy_enabled={rng.randint(1, 9)}\n"
    return [
        _mod_variant(
            "var-safe-join-root",
            "filesystem",
            "Fix `safe_join(root, rel)` in `path_guard.py` using `Path.is_relative_to` instead "
            "of string `startswith` to prevent sibling-prefix bypass.",
            "path_guard.py",
            "from pathlib import Path\n\n"
            "def safe_join(root: Path, rel: str) -> Path:\n"
            "    root_r = root.resolve()\n"
            "    target = (root_r / rel).resolve()\n"
            "    if not str(target).startswith(str(root_r)):\n"
            '        raise ValueError("escape")\n'
            "    return target\n",
            "    if not str(target).startswith(str(root_r)):\n",
            "    if not target.is_relative_to(root_r):\n",
            "Use Path.is_relative_to to block sibling-prefix bypasses.",
            "test_path_guard.py",
            "import tempfile, unittest\nfrom pathlib import Path\n"
            "from path_guard import safe_join\n\n"
            "class PathGuardTest(unittest.TestCase):\n"
            "    def test_sibling_bypass(self):\n"
            "        with tempfile.TemporaryDirectory() as d:\n"
            "            root = Path(d) / 'app'\n"
            "            root.mkdir()\n"
            "            with self.assertRaises(ValueError):\n"
            "                safe_join(root, '../app2/secret')\n",
        ),
        {
            "task_id": "var-create-marker-file",
            "category": "filesystem",
            "instruction": (
                f"Create a new file `health_marker.py` defining `MARKER = {marker_token!r}`."
            ),
            "setup_files": {"README.txt": "Add health_marker.py exporting MARKER.\n"},
            "tests_files": {
                "test_health_marker.py": (
                    "import unittest\n"
                    "from health_marker import MARKER\n\n"
                    "class MarkerTest(unittest.TestCase):\n"
                    f"    def test_marker(self): self.assertEqual(MARKER, {marker_token!r})\n"
                )
            },
            "patches": [
                PatchAction(
                    path="health_marker.py",
                    mode="create",
                    old=None,
                    new=f"MARKER = {marker_token!r}\n",
                )
            ],
            "summary": "Create health_marker.py exporting MARKER.",
        },
        {
            "task_id": "var-delete-stale-file",
            "category": "filesystem",
            "instruction": "Delete the obsolete `legacy_flag.txt` file from the workspace.",
            "setup_files": {
                "legacy_flag.txt": stale_text,
                "app.py": "OK = True\n",
            },
            "tests_files": {
                "test_legacy_removed.py": (
                    "import unittest\nfrom pathlib import Path\n\n"
                    "class LegacyRemovedTest(unittest.TestCase):\n"
                    "    def test_deleted(self):\n"
                    "        self.assertFalse(Path('legacy_flag.txt').exists())\n"
                )
            },
            "patches": [
                PatchAction(
                    path="legacy_flag.txt",
                    mode="delete",
                    old=stale_text,
                    new=None,
                )
            ],
            "summary": "Delete obsolete legacy_flag.txt flag file.",
        },
        _mod_variant(
            "var-atomic-write-text",
            "filesystem",
            "Fix `atomic_write(path, text)` in `atomic_io.py` to write to a temp file in "
            "`path.parent` and call `os.replace` so failed writes leave the original untouched.",
            "atomic_io.py",
            "from pathlib import Path\n\n"
            "def atomic_write(path: Path, text: str) -> None:\n"
            '    path.write_text(text, encoding="utf-8")\n',
            '    path.write_text(text, encoding="utf-8")\n',
            "    import os, tempfile\n"
            "    tmp_name = None\n"
            "    try:\n"
            '        with tempfile.NamedTemporaryFile("w", encoding="utf-8", '
            "dir=path.parent, delete=False) as fh:\n"
            "            tmp_name = fh.name\n"
            "            fh.write(text)\n"
            "        os.replace(tmp_name, path)\n"
            "        tmp_name = None\n"
            "    finally:\n"
            "        if tmp_name and os.path.exists(tmp_name):\n"
            "            os.unlink(tmp_name)\n",
            "Write via temp file and os.replace for atomic updates.",
            "test_atomic_io.py",
            "import tempfile, unittest\nfrom pathlib import Path\n"
            "from atomic_io import atomic_write\n\n"
            "class AtomicIoTest(unittest.TestCase):\n"
            "    def test_atomic(self):\n"
            "        with tempfile.TemporaryDirectory() as d:\n"
            "            p = Path(d) / 'cfg.txt'\n"
            "            p.write_text('old', encoding='utf-8')\n"
            "            atomic_write(p, 'new')\n"
            "            self.assertEqual(p.read_text(encoding='utf-8'), 'new')\n"
            "            with self.assertRaises(TypeError): atomic_write(p, 123)\n"
            "            self.assertEqual(p.read_text(encoding='utf-8'), 'new')\n",
        ),
        _mod_variant(
            "var-norm-posix-relpath",
            "filesystem",
            "Fix `norm_relpath(raw)` in `relnorm.py` to normalize `./a/b` to `a/b` and reject "
            "backslashes, NUL bytes, leading `/`, and `..` segments.",
            "relnorm.py",
            "def norm_relpath(raw: str) -> str:\n    return raw.strip()\n",
            "    return raw.strip()\n",
            "    from pathlib import PurePosixPath\n"
            '    if "\\x00" in raw or "\\\\" in raw:\n'
            '        raise ValueError("invalid char")\n'
            "    p = PurePosixPath(raw.strip())\n"
            '    if p.is_absolute() or ".." in p.parts or p.as_posix() == ".":\n'
            '        raise ValueError("unsafe path")\n'
            "    return p.as_posix()\n",
            "Normalize POSIX relative path and reject traversal/absolute paths.",
            "test_relnorm.py",
            "import unittest\nfrom relnorm import norm_relpath\n\n"
            "class RelnormTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(norm_relpath("./a/b.py"), "a/b.py")\n'
            "    def test_bad(self):\n"
            '        for bad in ("/etc/passwd", "../a", "a\\\\b", "a\\x00b", "."):\n'
            "            with self.assertRaises(ValueError): norm_relpath(bad)\n",
        ),
        _mod_variant(
            "var-list-ext-sorted",
            "filesystem",
            "Fix `list_by_ext(root, ext)` in `list_ext.py` to return sorted relative POSIX paths "
            "matching `ext` case-insensitively while skipping hidden dotfiles.",
            "list_ext.py",
            "from pathlib import Path\n\n"
            "def list_by_ext(root: Path, ext: str) -> list[str]:\n"
            '    return [p.relative_to(root).as_posix() for p in root.rglob(f"*{ext}") '
            "if p.is_file()]\n",
            '    return [p.relative_to(root).as_posix() for p in root.rglob(f"*{ext}") '
            "if p.is_file()]\n",
            "    want = ext.lower()\n"
            "    return sorted(\n"
            "        p.relative_to(root).as_posix()\n"
            '        for p in root.rglob("*")\n'
            "        if p.is_file() and p.suffix.lower() == want\n"
            '        and not any(part.startswith(".") for part in p.relative_to(root).parts)\n'
            "    )\n",
            "Filter hidden dotfiles, match suffix case-insensitively, and sort.",
            "test_list_ext.py",
            "import tempfile, unittest\nfrom pathlib import Path\n"
            "from list_ext import list_by_ext\n\n"
            "class ListExtTest(unittest.TestCase):\n"
            "    def test_filter(self):\n"
            "        with tempfile.TemporaryDirectory() as d:\n"
            "            r = Path(d)\n"
            "            (r / 'b.PY').write_text('')\n"
            "            (r / 'a.py').write_text('')\n"
            "            (r / '.hidden.py').write_text('')\n"
            "            self.assertEqual(list_by_ext(r, '.py'), ['a.py', 'b.PY'])\n",
        ),
        _mod_variant(
            "var-ensure-trailing-newline",
            "filesystem",
            "Fix `ensure_newline(text)` in `eol.py` to leave empty strings empty and append `\\n` "
            "only when not already terminated with `\\n`.",
            "eol.py",
            'def ensure_newline(text: str) -> str:\n    return text + "\\n"\n',
            '    return text + "\\n"\n',
            '    if not text or text.endswith("\\n"):\n        return text\n'
            '    return text + "\\n"\n',
            "Avoid double newline and preserve empty string.",
            "test_eol.py",
            "import unittest\nfrom eol import ensure_newline\n\n"
            "class EolTest(unittest.TestCase):\n"
            "    def test_eol(self):\n"
            '        self.assertEqual(ensure_newline(""), "")\n'
            '        self.assertEqual(ensure_newline("a\\n"), "a\\n")\n'
            '        self.assertEqual(ensure_newline("a"), "a\\n")\n',
        ),
        _mod_variant(
            "var-dedupe-path-parts",
            "filesystem",
            "Fix `clean_parts(rel)` in `parts.py` to drop empty and `.` segments and raise "
            "`ValueError` on `..`.",
            "parts.py",
            'def clean_parts(rel: str) -> list[str]:\n    return rel.split("/")\n',
            '    return rel.split("/")\n',
            "    out: list[str] = []\n"
            '    for part in rel.split("/"):\n'
            '        if not part or part == ".":\n            continue\n'
            '        if part == "..":\n            raise ValueError("traversal forbidden")\n'
            "        out.append(part)\n"
            "    return out\n",
            "Strip empty/dot path parts and reject parent traversal.",
            "test_parts.py",
            "import unittest\nfrom parts import clean_parts\n\n"
            "class PartsTest(unittest.TestCase):\n"
            '    def test_ok(self): self.assertEqual(clean_parts("./a//./b"), ["a", "b"])\n'
            "    def test_bad(self):\n"
            '        with self.assertRaises(ValueError): clean_parts("a/../b")\n',
        ),
        _mod_variant(
            "var-read-utf8-bounded",
            "filesystem",
            "Fix `read_bounded(path, max_bytes)` in `bounded_read.py` to read at most "
            "`max_bytes + 1` bytes and raise `ValueError` if exceeded.",
            "bounded_read.py",
            "from pathlib import Path\n\n"
            "def read_bounded(path: Path, max_bytes: int) -> str:\n"
            '    return path.read_text(encoding="utf-8")\n',
            '    return path.read_text(encoding="utf-8")\n',
            '    with path.open("rb") as fh:\n'
            "        raw = fh.read(max_bytes + 1)\n"
            "    if len(raw) > max_bytes:\n"
            '        raise ValueError("file exceeds max_bytes")\n'
            '    return raw.decode("utf-8")\n',
            "Read at most max_bytes + 1 bytes and reject oversized files.",
            "test_bounded_read.py",
            "import tempfile, unittest\nfrom pathlib import Path\n"
            "from bounded_read import read_bounded\n\n"
            "class BoundedReadTest(unittest.TestCase):\n"
            "    def test_limit(self):\n"
            "        with tempfile.TemporaryDirectory() as d:\n"
            "            p = Path(d) / 'f.txt'\n"
            "            p.write_text('abcdef', encoding='utf-8')\n"
            "            self.assertEqual(read_bounded(p, 6), 'abcdef')\n"
            "            with self.assertRaises(ValueError): read_bounded(p, 5)\n",
        ),
        _mod_variant(
            "var-swap-extension",
            "filesystem",
            "Fix `swap_ext(path_str, new_ext)` in `extswap.py` to replace only the final file "
            "extension (normalizing leading dot).",
            "extswap.py",
            "def swap_ext(path_str: str, new_ext: str) -> str:\n"
            '    return path_str.replace(".txt", new_ext)\n',
            '    return path_str.replace(".txt", new_ext)\n',
            "    from pathlib import PurePosixPath\n"
            '    ext = new_ext if new_ext.startswith(".") else "." + new_ext\n'
            "    return PurePosixPath(path_str).with_suffix(ext).as_posix()\n",
            "Use PurePosixPath.with_suffix to swap only the final suffix.",
            "test_extswap.py",
            "import unittest\nfrom extswap import swap_ext\n\n"
            "class ExtswapTest(unittest.TestCase):\n"
            "    def test_swap(self):\n"
            '        self.assertEqual(swap_ext("dir.txt/notes.txt", "md"), "dir.txt/notes.md")\n',
        ),
    ]


def _build_synthetic_variants(*, seed: int = 42) -> list[ExportedTask]:
    """Build 70 seeded variants across 7 categories with stratified 3-way splits."""
    rng = random.Random(seed)
    all_specs: list[dict[str, object]] = [
        *_arithmetic_variants(rng),
        *_type_safety_variants(rng),
        *_async_variants(rng),
        *_serialization_variants(rng),
        *_algorithms_variants(rng),
        *_security_variants(rng),
        *_filesystem_variants(rng),
    ]

    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for spec in all_specs:
        by_category[str(spec["category"])].append(spec)

    records: list[ExportedTask] = []
    for category in sorted(by_category):
        specs = sorted(by_category[category], key=lambda s: str(s["task_id"]))
        rng.shuffle(specs)
        # 10 per category -> 1 benchmark, 2 eval, 7 train (stratified).
        for idx, spec in enumerate(specs):
            if idx == 0:
                split_val: SplitName = "benchmark"
            elif idx in (1, 2):
                split_val = "eval"
            else:
                split_val = "train"
            setup_files = dict(spec["setup_files"])  # type: ignore[arg-type]
            tests_files = dict(spec["tests_files"])  # type: ignore[arg-type]
            patches: list[PatchAction] = list(spec["patches"])  # type: ignore[arg-type]
            completion = ModelCompletion(summary=str(spec["summary"]), patches=patches)
            records.append(
                ExportedTask(
                    task_id=str(spec["task_id"]),
                    split=split_val,
                    category=category,
                    source="synthetic-variant",
                    prompt=_format_prompt(str(spec["instruction"]), setup_files),
                    setup_files=setup_files,
                    tests_files=tests_files,
                    expected_files=sorted({p.path for p in patches}),
                    gold_completion_json=completion.model_dump_json(),
                    timeout_sec=15,
                )
            )
    return records


def export_dataset(
    *,
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    out_dir: Path = Path("data"),
    eval_sandbox_ids: frozenset[str] = DEFAULT_EVAL_SANDBOX_IDS,
    include_variants: bool = True,
    seed: int = 42,
) -> dict[str, Path | int]:
    """Export strictly disjoint ``train.jsonl``, ``eval.jsonl``, and ``benchmark.jsonl``."""
    sandbox_tasks = discover_tasks(tasks_dir)
    discovered_ids = {t.manifest.task_id for t in sandbox_tasks}
    missing_eval_ids = sorted(eval_sandbox_ids - discovered_ids)
    if missing_eval_ids:
        raise ValueError(
            f"Unknown task IDs in eval_sandbox_ids: {missing_eval_ids} "
            f"(available: {sorted(discovered_ids)})"
        )
    records = [_export_sandbox_task(t, eval_ids=eval_sandbox_ids) for t in sandbox_tasks]
    if include_variants:
        records.extend(_build_synthetic_variants(seed=seed))

    train_records = [r for r in records if r.split == "train"]
    eval_records = [r for r in records if r.split == "eval"]
    benchmark_records = [r for r in records if r.split == "benchmark"]

    split_sets = {
        "train": {r.task_id for r in train_records},
        "eval": {r.task_id for r in eval_records},
        "benchmark": {r.task_id for r in benchmark_records},
    }
    split_lists = {
        "train": train_records,
        "eval": eval_records,
        "benchmark": benchmark_records,
    }
    for name, id_set in split_sets.items():
        if len(id_set) != len(split_lists[name]):
            raise ValueError(f"Duplicate task_id detected within {name} split")

    for left, right in (("train", "eval"), ("train", "benchmark"), ("eval", "benchmark")):
        overlap = split_sets[left] & split_sets[right]
        if overlap:
            raise ValueError(f"{left}/{right} task_id leakage detected: {sorted(overlap)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    benchmark_path = out_dir / "benchmark.jsonl"

    for path, rows in (
        (train_path, train_records),
        (eval_path, eval_records),
        (benchmark_path, benchmark_records),
    ):
        payload = "\n".join(r.model_dump_json() for r in rows)
        path.write_text((payload + "\n") if payload else "", encoding="utf-8")

    return {
        "train_path": train_path,
        "eval_path": eval_path,
        "benchmark_path": benchmark_path,
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "benchmark_count": len(benchmark_records),
    }


def load_jsonl(path: Path) -> list[ExportedTask]:
    """Read exported JSONL records back as validated ``ExportedTask`` models."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [ExportedTask.model_validate(json.loads(ln)) for ln in lines]
