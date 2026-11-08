import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from v4finbench.data.schema import COUNTRY_COL, FIRM_COL


@dataclass(frozen=True)
class RunResult:
    model: str
    horizon: int
    test_year: int
    validation_f1: float
    metrics: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)
    test_idx: np.ndarray | None = field(default=None, repr=False)
    test_labels: np.ndarray | None = field(default=None, repr=False)
    test_scores: np.ndarray | None = field(default=None, repr=False)
    unseen_firm: np.ndarray | None = field(default=None, repr=False)
    val_idx: np.ndarray | None = field(default=None, repr=False)
    val_labels: np.ndarray | None = field(default=None, repr=False)
    val_scores: np.ndarray | None = field(default=None, repr=False)

    def to_row(self) -> dict[str, Any]:
        details = {
            key: json.dumps(value, sort_keys=True, default=str)
            if isinstance(value, dict | list)
            else value
            for key, value in self.details.items()
        }
        return {
            "model": self.model,
            "horizon": self.horizon,
            "test_year": self.test_year,
            "validation_f1": self.validation_f1,
            **details,
            **self.metrics,
        }


def cell_dir(root: Path, horizon: int, test_year: int) -> Path:
    return Path(root) / f"h{horizon}" / f"Y{test_year}"


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "host": platform.node(),
        "machine": platform.machine(),
        "n_cpus": os.cpu_count(),
    }
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name()
    return info


def write_scores(path: str | Path, result: RunResult, df: pd.DataFrame) -> Path:
    if result.test_idx is None or result.val_idx is None:
        raise ValueError("RunResult has no test or validation scores to write.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    threshold = result.metrics["threshold"]

    def frame(split, idx, labels, scores, unseen):
        idx = np.asarray(idx, dtype=np.int64)
        return pd.DataFrame(
            {
                "model": result.model,
                "horizon": result.horizon,
                "test_year": result.test_year,
                "split": split,
                "row_idx": idx,
                FIRM_COL: df[FIRM_COL].to_numpy()[idx],
                COUNTRY_COL: df[COUNTRY_COL].to_numpy()[idx],
                "y_true": labels,
                "score": scores,
                "y_pred": scores >= threshold,
                "unseen_firm": unseen,
            }
        )

    pd.concat(
        [
            frame("val", result.val_idx, result.val_labels, result.val_scores, False),
            frame(
                "test",
                result.test_idx,
                result.test_labels,
                result.test_scores,
                result.unseen_firm,
            ),
        ],
        ignore_index=True,
    ).to_parquet(path, index=False)
    return path


PACKAGES = ("scikit-learn", "optuna", "xgboost", "lightgbm", "catboost", "torch")
PACKAGES += ("pytabkit", "tabpfn", "tabicl")
PACKAGE_DIR = Path(__file__).resolve().parents[1]


@functools.cache
def file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


@functools.cache
def code_hash() -> str:
    code = b"".join(path.read_bytes() for path in sorted(PACKAGE_DIR.rglob("*.py")))
    return hashlib.sha256(code).hexdigest()[:16]


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def provenance(settings: dict[str, Any], data_file: str | Path) -> dict[str, Any]:
    git = ["git", "-C", str(PACKAGE_DIR)]
    settings_json = json.dumps(settings, sort_keys=True, default=str).encode()
    return {
        "settings": hashlib.sha256(settings_json).hexdigest()[:16],
        "code": code_hash(),
        "data": file_hash(str(data_file)),
        "versions": {package: _version(package) for package in PACKAGES},
        "commit": subprocess.run(
            [*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
    }


def is_current(metrics_path: Path, expected: dict[str, Any]) -> bool:
    if not metrics_path.exists():
        return False
    stored = json.loads(metrics_path.read_text(encoding="utf-8")).get("provenance", {})
    keys = ("settings", "code", "data", "versions")
    return all(stored.get(key) == expected[key] for key in keys)


def save_run(cell: Path, result: RunResult, df: pd.DataFrame, run: dict) -> None:
    write_scores(cell / f"{result.model}.parquet", result, df)
    (cell / f"{result.model}.metrics.json").write_text(
        json.dumps(
            result.to_row() | hardware() | {"provenance": run}, indent=2, default=str
        ),
        encoding="utf-8",
    )
