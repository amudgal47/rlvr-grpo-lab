"""Validate a GRPO ablation JSON report against strict GrpoAblationReport schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import ValidationError

from rlvr_lab.schemas.ablation import GrpoAblationReport


def validate_report_file(path: Path) -> GrpoAblationReport:
    raw = path.read_text(encoding="utf-8")

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant rejected: {token}")

    data = json.loads(raw, parse_constant=_reject_constant)
    return GrpoAblationReport.model_validate(data)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("Usage: validate_ablation_report.py <path-to-report.json>", file=sys.stderr)
        return 1
    target = Path(args[0])
    try:
        report = validate_report_file(target)
    except (OSError, ValueError, ValidationError) as exc:
        print(f"INVALID report {target}: {exc}", file=sys.stderr)
        return 1
    print(
        f"VALID report {target}: model={report.model_name} gpu={report.gpu_name} "
        f"runs={[r.name for r in report.runs]} cost_usd={report.cost_usd}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
