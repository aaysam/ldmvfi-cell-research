from pathlib import Path
from typing import Any

import yaml

from ldmvfi_cell.paths import assert_no_absolute_paths


def load_yaml(path: str | Path, *, forbid_absolute_paths: bool = True) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected mapping in {path}, got {type(payload).__name__}")
    if forbid_absolute_paths:
        assert_no_absolute_paths(payload, str(path))
    return payload

