from __future__ import annotations

import json
from typing import Any


VALIDITY_KEYS = ("valid", "passed", "overall_passed")


def validation_succeeded(report: dict[str, Any]) -> bool:
    for key in VALIDITY_KEYS:
        value = report.get(key)
        if isinstance(value, bool):
            return value
    raise ValueError(f"validation report must declare one boolean validity key: {', '.join(VALIDITY_KEYS)}")


def emit_validation_result(report: dict[str, Any]) -> dict[str, Any]:
    """Print one structured validation result and fail closed when it is invalid."""

    print(json.dumps(report, indent=2, sort_keys=True))
    if not validation_succeeded(report):
        raise SystemExit(1)
    return report
