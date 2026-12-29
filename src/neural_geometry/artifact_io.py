from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def write_json_object(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def assert_path_outside_repo(path: Path, repo_root: Path) -> None:
    resolved_path = path.expanduser().resolve()
    resolved_repo = repo_root.expanduser().resolve()
    if resolved_path == resolved_repo or resolved_repo in resolved_path.parents:
        raise RuntimeError(f"refuse to write generated artifacts inside repo: {resolved_path}")


def canonical_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
