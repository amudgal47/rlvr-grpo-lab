"""Export tiny-agent-sandbox tasks plus deterministic repair variants into disjoint JSONL splits.

Every exported record contains:
  - ``task_id``
  - ``split`` (``"train"`` or ``"eval"`` — strictly disjoint)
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
import re
from pathlib import Path
from typing import Literal

from agent_sandbox.runtime.safety import check_no_special_files
from agent_sandbox.tasks import LoadedTask, discover_tasks
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rlvr_lab.schemas.completion import ModelCompletion, PatchAction, validate_safe_file_key

DEFAULT_TASKS_DIR = Path(__file__).resolve().parents[4] / "tiny-agent-sandbox" / "tasks"
DEFAULT_EVAL_SANDBOX_IDS = frozenset({"async-retry-backoff", "log-redactor"})

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

_OUTPUT_CONTRACT = (
    "Respond ONLY with a single raw JSON object (no markdown fences, no prose, no <think> tags) "
    "matching this exact schema:\n"
    '{"summary": "<brief explanation <=500 chars>", '
    '"patches": [{"path": "<relative file>", "old": "<exact existing snippet>", '
    '"new": "<replacement snippet>"}]}'
)


class ExportedTask(BaseModel):
    """Serializable JSONL record consumed by GRPO training and held-out evaluation."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    split: Literal["train", "eval"]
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


def unified_diff_to_patch_actions(patch_text: str) -> list[PatchAction]:
    """Convert a unified diff into exact-match ``PatchAction`` entries."""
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

        if old_hdr == "/dev/null":
            target = new_hdr[2:] if new_hdr.startswith("b/") else new_hdr
            raise ValueError(
                f"pure-addition diff (/dev/null) is not supported by exact-match PatchAction: "
                f"{target!r}"
            )
        if new_hdr == "/dev/null":
            target = old_hdr[2:] if old_hdr.startswith("a/") else old_hdr
            raise ValueError(
                f"pure-deletion diff (/dev/null) is not supported by exact-match PatchAction: "
                f"{target!r}"
            )

        rel = new_hdr
        if rel.startswith(("a/", "b/")):
            rel = rel[2:]

        while idx < len(lines) and not lines[idx].startswith("--- "):
            if not lines[idx].startswith("@@ "):
                idx += 1
                continue
            if not _HUNK_RE.match(lines[idx]):
                raise ValueError(f"invalid hunk header: {lines[idx]!r}")
            idx += 1
            old_parts: list[str] = []
            new_parts: list[str] = []
            while idx < len(lines) and not lines[idx].startswith(("@@ ", "--- ")):
                hline = lines[idx]
                idx += 1
                if hline.startswith("\\"):
                    continue
                tag, body = hline[0], hline[1:]
                if tag == " ":
                    old_parts.append(body)
                    new_parts.append(body)
                elif tag == "-":
                    old_parts.append(body)
                elif tag == "+":
                    new_parts.append(body)
                else:
                    raise ValueError(f"unexpected diff prefix {tag!r} in {rel}")
            if old_parts:
                actions.append(
                    PatchAction(path=rel, old="".join(old_parts), new="".join(new_parts))
                )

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
    split: Literal["train", "eval"] = "eval" if task.manifest.task_id in eval_ids else "train"
    expected_files = sorted({p.path for p in patches})
    return ExportedTask(
        task_id=task.manifest.task_id,
        split=split,
        source="tiny-agent-sandbox",
        prompt=_format_prompt(task.manifest.prompt, setup_files),
        setup_files=setup_files,
        tests_files=tests_files,
        expected_files=expected_files,
        gold_completion_json=completion.model_dump_json(),
        timeout_sec=task.manifest.timeout_sec,
        base_image=task.manifest.base_image,
    )


def _build_synthetic_variants() -> list[ExportedTask]:
    """Deterministic programmatic coding-repair variants with disjoint train/eval splits."""
    specs: list[dict[str, object]] = [
        # --- TRAIN variants (6) ---
        {
            "task_id": "var-clamp-range",
            "split": "train",
            "instruction": (
                "Fix `clamp(value, low, high)` in `math_utils.py` so it clamps `value` "
                "into `[low, high]` and raises `ValueError` if `low > high`."
            ),
            "file": "math_utils.py",
            "setup": (
                "def clamp(value: float, low: float, high: float) -> float:\n"
                "    return value\n"
            ),
            "old": "    return value\n",
            "new": (
                "    if low > high:\n"
                '        raise ValueError("low must not exceed high")\n'
                "    return max(low, min(value, high))\n"
            ),
            "summary": "Validate bounds and clamp value to [low, high].",
            "test_file": "test_math_utils.py",
            "test_code": (
                "import unittest\n"
                "from math_utils import clamp\n\n\n"
                "class ClampTest(unittest.TestCase):\n"
                "    def test_clamps_bounds(self):\n"
                "        self.assertEqual(clamp(-5, 0, 10), 0)\n"
                "        self.assertEqual(clamp(5, 0, 10), 5)\n"
                "        self.assertEqual(clamp(15, 0, 10), 10)\n\n"
                "    def test_rejects_inverted_bounds(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            clamp(5, 10, 0)\n"
            ),
        },
        {
            "task_id": "var-dedupe-preserve-order",
            "split": "train",
            "instruction": (
                "Fix `dedupe_preserve_order(items)` in `seq_utils.py` so it removes duplicates "
                "while preserving the first-seen order."
            ),
            "file": "seq_utils.py",
            "setup": (
                "def dedupe_preserve_order(items: list[str]) -> list[str]:\n"
                "    return sorted(set(items))\n"
            ),
            "old": "    return sorted(set(items))\n",
            "new": "    return list(dict.fromkeys(items))\n",
            "summary": "Preserve first-seen order using dict.fromkeys.",
            "test_file": "test_seq_utils.py",
            "test_code": (
                "import unittest\n"
                "from seq_utils import dedupe_preserve_order\n\n\n"
                "class DedupeTest(unittest.TestCase):\n"
                "    def test_preserves_order(self):\n"
                '        self.assertEqual(dedupe_preserve_order(["b", "a", "b", "c", "a"]), '
                '["b", "a", "c"])\n\n'
                "    def test_empty_input(self):\n"
                "        self.assertEqual(dedupe_preserve_order([]), [])\n"
            ),
        },
        {
            "task_id": "var-safe-divide",
            "split": "train",
            "instruction": (
                "Fix `safe_divide(numerator, denominator, default=0.0)` in `ratio.py` so it "
                "returns `default` when `denominator == 0` instead of raising ZeroDivisionError."
            ),
            "file": "ratio.py",
            "setup": (
                "def safe_divide(numerator: float, denominator: float, "
                "default: float = 0.0) -> float:\n"
                "    return numerator / denominator\n"
            ),
            "old": "    return numerator / denominator\n",
            "new": (
                "    if denominator == 0:\n"
                "        return default\n"
                "    return numerator / denominator\n"
            ),
            "summary": "Return default when denominator is zero.",
            "test_file": "test_ratio.py",
            "test_code": (
                "import unittest\n"
                "from ratio import safe_divide\n\n\n"
                "class RatioTest(unittest.TestCase):\n"
                "    def test_normal_division(self):\n"
                "        self.assertEqual(safe_divide(10, 4), 2.5)\n\n"
                "    def test_zero_denominator(self):\n"
                "        self.assertEqual(safe_divide(10, 0, default=-1.0), -1.0)\n"
            ),
        },
        {
            "task_id": "var-parse-kv-line",
            "split": "train",
            "instruction": (
                "Fix `parse_kv(line)` in `kv_parser.py` so it splits on the FIRST `=` only, "
                "strips surrounding whitespace from key and value, and rejects lines missing `=`."
            ),
            "file": "kv_parser.py",
            "setup": (
                "def parse_kv(line: str) -> tuple[str, str]:\n"
                '    key, value = line.split("=")\n'
                "    return key, value\n"
            ),
            "old": '    key, value = line.split("=")\n    return key, value\n',
            "new": (
                '    if "=" not in line:\n'
                '        raise ValueError("missing = delimiter")\n'
                '    key, value = line.split("=", 1)\n'
                "    return key.strip(), value.strip()\n"
            ),
            "summary": "Split on first '=' and strip key/value whitespace.",
            "test_file": "test_kv_parser.py",
            "test_code": (
                "import unittest\n"
                "from kv_parser import parse_kv\n\n\n"
                "class KvParserTest(unittest.TestCase):\n"
                "    def test_value_with_equals(self):\n"
                '        self.assertEqual(parse_kv(" token = a=b== "), ("token", "a=b=="))\n\n'
                "    def test_missing_equals(self):\n"
                "        with self.assertRaises(ValueError):\n"
                '            parse_kv("invalid-line")\n'
            ),
        },
        {
            "task_id": "var-discount-floor",
            "split": "train",
            "instruction": (
                "Fix `apply_discount(price, percent)` in `pricing.py` so it subtracts the "
                "percentage discount, rounds to 2 decimals, and raises `ValueError` "
                "outside [0, 100]."
            ),
            "file": "pricing.py",
            "setup": (
                "def apply_discount(price: float, percent: float) -> float:\n"
                "    return round(price * (percent / 100.0), 2)\n"
            ),
            "old": "    return round(price * (percent / 100.0), 2)\n",
            "new": (
                "    if not 0.0 <= percent <= 100.0:\n"
                '        raise ValueError("percent must be between 0 and 100")\n'
                "    return round(price * (1.0 - percent / 100.0), 2)\n"
            ),
            "summary": "Validate discount range and subtract percent from price.",
            "test_file": "test_pricing.py",
            "test_code": (
                "import unittest\n"
                "from pricing import apply_discount\n\n\n"
                "class PricingTest(unittest.TestCase):\n"
                "    def test_twenty_percent_off(self):\n"
                "        self.assertEqual(apply_discount(50.0, 20.0), 40.0)\n\n"
                "    def test_rejects_invalid_percent(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            apply_discount(50.0, 120.0)\n"
            ),
        },
        {
            "task_id": "var-chunk-list",
            "split": "train",
            "instruction": (
                "Fix `chunk_list(items, size)` in `chunker.py` so it splits `items` into "
                "consecutive chunks of length `size` and raises `ValueError` when `size <= 0`."
            ),
            "file": "chunker.py",
            "setup": (
                "def chunk_list(items: list[int], size: int) -> list[list[int]]:\n"
                "    return [items[i : i + size - 1] for i in range(0, len(items), size)]\n"
            ),
            "old": "    return [items[i : i + size - 1] for i in range(0, len(items), size)]\n",
            "new": (
                "    if size <= 0:\n"
                '        raise ValueError("chunk size must be positive")\n'
                "    return [items[i : i + size] for i in range(0, len(items), size)]\n"
            ),
            "summary": "Validate positive chunk size and fix slice off-by-one.",
            "test_file": "test_chunker.py",
            "test_code": (
                "import unittest\n"
                "from chunker import chunk_list\n\n\n"
                "class ChunkerTest(unittest.TestCase):\n"
                "    def test_even_and_trailing_chunks(self):\n"
                "        self.assertEqual(\n"
                "            chunk_list([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]\n"
                "        )\n\n"
                "    def test_rejects_non_positive_size(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            chunk_list([1, 2], 0)\n"
            ),
        },
        # --- EVAL variants (4 held-out) ---
        {
            "task_id": "var-slugify-text",
            "split": "eval",
            "instruction": (
                "Fix `slugify(text)` in `slug.py` so it lowercases, replaces runs of non-alnum "
                "characters with a single `-`, and strips leading/trailing hyphens."
            ),
            "file": "slug.py",
            "setup": (
                "def slugify(text: str) -> str:\n"
                '    return text.lower().replace(" ", "-")\n'
            ),
            "old": 'def slugify(text: str) -> str:\n    return text.lower().replace(" ", "-")\n',
            "new": (
                "import re\n\n\n"
                "def slugify(text: str) -> str:\n"
                '    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")\n'
            ),
            "summary": "Collapse non-alphanumeric runs to single hyphens and strip edges.",
            "test_file": "test_slug.py",
            "test_code": (
                "import unittest\n"
                "from slug import slugify\n\n\n"
                "class SlugTest(unittest.TestCase):\n"
                "    def test_normalizes_punctuation_and_spaces(self):\n"
                '        self.assertEqual(slugify("  Hello, World!! v2  "), "hello-world-v2")\n\n'
                "    def test_only_symbols(self):\n"
                '        self.assertEqual(slugify("!!!"), "")\n'
            ),
        },
        {
            "task_id": "var-moving-average",
            "split": "eval",
            "instruction": (
                "Fix `moving_average(values, window)` in `stats_utils.py` so it returns the "
                "exact sliding-window averages rounded to 2 decimals and rejects `window <= 0`."
            ),
            "file": "stats_utils.py",
            "setup": (
                "def moving_average(values: list[float], window: int) -> list[float]:\n"
                "    return [round(sum(values[i : i + window]), 2) "
                "for i in range(len(values) - window + 1)]\n"
            ),
            "old": (
                "    return [round(sum(values[i : i + window]), 2) "
                "for i in range(len(values) - window + 1)]\n"
            ),
            "new": (
                "    if window <= 0:\n"
                '        raise ValueError("window must be positive")\n'
                "    if window > len(values):\n"
                "        return []\n"
                "    return [\n"
                "        round(sum(values[i : i + window]) / window, 2)\n"
                "        for i in range(len(values) - window + 1)\n"
                "    ]\n"
            ),
            "summary": "Divide window sum by window length and validate window size.",
            "test_file": "test_stats_utils.py",
            "test_code": (
                "import unittest\n"
                "from stats_utils import moving_average\n\n\n"
                "class MovingAverageTest(unittest.TestCase):\n"
                "    def test_computes_means(self):\n"
                "        self.assertEqual(moving_average([2, 4, 6, 8], 2), [3.0, 5.0, 7.0])\n\n"
                "    def test_rejects_bad_window_and_short_input(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            moving_average([1, 2], 0)\n"
                "        self.assertEqual(moving_average([1], 3), [])\n"
            ),
        },
        {
            "task_id": "var-merge-defaults",
            "split": "eval",
            "instruction": (
                "Fix `merge_defaults(user_cfg, defaults)` in `cfg_merge.py` so it returns a new "
                "dict without mutating `defaults`, preserving explicit falsy values like `0` or "
                "`False` from `user_cfg`."
            ),
            "file": "cfg_merge.py",
            "setup": (
                "def merge_defaults(user_cfg: dict[str, object], defaults: dict[str, object]) "
                "-> dict[str, object]:\n"
                "    for key, val in user_cfg.items():\n"
                "        if val:\n"
                "            defaults[key] = val\n"
                "    return defaults\n"
            ),
            "old": (
                "    for key, val in user_cfg.items():\n"
                "        if val:\n"
                "            defaults[key] = val\n"
                "    return defaults\n"
            ),
            "new": (
                "    merged = dict(defaults)\n"
                "    for key, val in user_cfg.items():\n"
                "        if val is not None:\n"
                "            merged[key] = val\n"
                "    return merged\n"
            ),
            "summary": "Copy defaults before merging and keep falsy non-None user values.",
            "test_file": "test_cfg_merge.py",
            "test_code": (
                "import unittest\n"
                "from cfg_merge import merge_defaults\n\n\n"
                "class MergeDefaultsTest(unittest.TestCase):\n"
                "    def test_preserves_falsy_and_does_not_mutate_defaults(self):\n"
                '        defaults = {"retries": 3, "enabled": True, "label": "prod"}\n'
                '        user = {"retries": 0, "enabled": False, "label": None}\n'
                "        merged = merge_defaults(user, defaults)\n"
                '        self.assertEqual(merged, {"retries": 0, "enabled": False, '
                '"label": "prod"})\n'
                '        self.assertEqual(defaults["retries"], 3)\n'
            ),
        },
        {
            "task_id": "var-safe-int-parse",
            "split": "eval",
            "instruction": (
                "Fix `parse_positive_int(raw)` in `int_parse.py` so it strips whitespace, "
                "parses base-10 integers, rejects booleans, and raises `ValueError` "
                "for values <= 0."
            ),
            "file": "int_parse.py",
            "setup": (
                "def parse_positive_int(raw: object) -> int:\n"
                "    return int(str(raw))\n"
            ),
            "old": "    return int(str(raw))\n",
            "new": (
                "    if isinstance(raw, bool):\n"
                '        raise ValueError("boolean is not a valid positive integer")\n'
                "    value = int(str(raw).strip())\n"
                "    if value <= 0:\n"
                '        raise ValueError("value must be positive")\n'
                "    return value\n"
            ),
            "summary": "Reject booleans and non-positive values when parsing ints.",
            "test_file": "test_int_parse.py",
            "test_code": (
                "import unittest\n"
                "from int_parse import parse_positive_int\n\n\n"
                "class IntParseTest(unittest.TestCase):\n"
                "    def test_parses_trimmed_positive_int(self):\n"
                '        self.assertEqual(parse_positive_int("  42 "), 42)\n\n'
                "    def test_rejects_zero_negative_and_bool(self):\n"
                "        for bad in (0, -3, True, False, 'abc'):\n"
                "            with self.assertRaises(ValueError):\n"
                "                parse_positive_int(bad)\n"
            ),
        },
    ]

    records: list[ExportedTask] = []
    for spec in specs:
        rel = str(spec["file"])
        setup_files = {rel: str(spec["setup"])}
        tests_files = {str(spec["test_file"]): str(spec["test_code"])}
        completion = ModelCompletion(
            summary=str(spec["summary"]),
            patches=[PatchAction(path=rel, old=str(spec["old"]), new=str(spec["new"]))],
        )
        split_val: Literal["train", "eval"] = "eval" if spec["split"] == "eval" else "train"
        records.append(
            ExportedTask(
                task_id=str(spec["task_id"]),
                split=split_val,
                source="synthetic-variant",
                prompt=_format_prompt(str(spec["instruction"]), setup_files),
                setup_files=setup_files,
                tests_files=tests_files,
                expected_files=[rel],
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
) -> dict[str, Path | int]:
    """Export disjoint ``train.jsonl`` and ``eval.jsonl`` datasets."""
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
        records.extend(_build_synthetic_variants())

    train_records = [r for r in records if r.split == "train"]
    eval_records = [r for r in records if r.split == "eval"]

    train_ids = {r.task_id for r in train_records}
    eval_ids = {r.task_id for r in eval_records}
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"Train/eval task_id leakage detected: {sorted(overlap)}")
    if len(train_ids) != len(train_records) or len(eval_ids) != len(eval_records):
        raise ValueError("Duplicate task_id detected within a split")

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"

    train_path.write_text(
        "\n".join(r.model_dump_json() for r in train_records) + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(r.model_dump_json() for r in eval_records) + "\n",
        encoding="utf-8",
    )
    return {
        "train_path": train_path,
        "eval_path": eval_path,
        "train_count": len(train_records),
        "eval_count": len(eval_records),
    }


def load_jsonl(path: Path) -> list[ExportedTask]:
    """Read exported JSONL records back as validated ``ExportedTask`` models."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [ExportedTask.model_validate(json.loads(ln)) for ln in lines]
