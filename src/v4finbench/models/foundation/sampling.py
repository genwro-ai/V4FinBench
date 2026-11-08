from dataclasses import dataclass
from typing import Literal

import numpy as np

SamplingStrategy = Literal["none", "undersample", "fill"]


@dataclass(frozen=True)
class SamplingConfig:
    strategy: SamplingStrategy = "none"
    random_state: int = 42
    minority_to_majority_ratio: float = 0.3
    max_rows: int | None = None


def apply_sampling(
    X: np.ndarray,
    y: np.ndarray,
    config: SamplingConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    keep = sample_indices(y, config or SamplingConfig())
    return np.asarray(X)[keep], y[keep]


def sample_indices(y: np.ndarray, config: SamplingConfig) -> np.ndarray:
    rng = np.random.default_rng(config.random_state)
    n_rows = len(y) if config.max_rows is None else min(len(y), config.max_rows)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    if config.strategy == "none":
        keep = np.arange(len(y))
    elif config.strategy == "undersample":
        n_negatives = round(len(positives) / config.minority_to_majority_ratio)
        keep = np.concatenate(
            [positives, rng.choice(negatives, min(n_negatives, len(negatives)), False)]
        )
    elif config.strategy == "fill":
        # every positive, then random negatives up to the row budget
        n_negatives = max(n_rows - len(positives), 0)
        keep = np.concatenate(
            [positives, rng.choice(negatives, min(n_negatives, len(negatives)), False)]
        )
    else:
        raise ValueError(f"Unknown sampling strategy: {config.strategy}")

    if len(keep) > n_rows:
        keep = keep[stratified_subsample(y[keep], n_rows, rng)]
    return rng.permutation(keep)


def stratified_subsample(
    y: np.ndarray, n_rows: int, rng: np.random.Generator
) -> np.ndarray:
    keep = [
        rng.choice(index, round(n_rows * len(index) / len(y)), replace=False)
        for index in (np.flatnonzero(y == label) for label in np.unique(y))
    ]
    return np.sort(np.concatenate(keep))
