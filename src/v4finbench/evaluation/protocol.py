import time
from typing import Any

import numpy as np
import pandas as pd

from v4finbench.data.preprocessing import SplitData
from v4finbench.data.schema import FIRM_COL
from v4finbench.data.splits import TemporalSplit
from v4finbench.evaluation.metrics import binary_classification_metrics
from v4finbench.evaluation.results import RunResult
from v4finbench.evaluation.thresholds import find_best_f1_threshold


def positive_score(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def unseen_firm_mask(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    firm_col: str = FIRM_COL,
) -> np.ndarray:
    firms = df[firm_col].to_numpy()
    return ~np.isin(firms[test_idx], firms[train_idx])


def finish_run(
    model_name: str,
    df: pd.DataFrame,
    split: TemporalSplit,
    data: SplitData,
    model,
    val_score: np.ndarray,
    trials: list[dict[str, Any]],
    selected: dict[str, Any],
    details: dict[str, Any],
) -> RunResult:
    threshold = find_best_f1_threshold(data.y_val, val_score)
    start = time.perf_counter()
    test_score = positive_score(model, data.X_test)
    test_seconds = time.perf_counter() - start
    unseen = unseen_firm_mask(df, split.train_idx, split.test_idx)
    return RunResult(
        model=model_name,
        horizon=split.horizon,
        test_year=split.test_year,
        validation_f1=binary_classification_metrics(data.y_val, val_score, threshold)[
            "f1"
        ],
        metrics=binary_classification_metrics(data.y_test, test_score, threshold),
        details={
            **details,
            "train_seconds": selected["train_seconds"],
            "val_inference_seconds": selected["val_inference_seconds"],
            "test_inference_seconds": round(test_seconds, 2),
            "test_rows_per_second": round(len(test_score) / test_seconds),
            "tuning_train_seconds": round(sum(t["train_seconds"] for t in trials), 2),
            "tuning_val_inference_seconds": round(
                sum(t["val_inference_seconds"] for t in trials), 2
            ),
            "trials": trials,
        },
        test_idx=split.test_idx,
        test_labels=data.y_test,
        test_scores=test_score,
        unseen_firm=unseen,
        val_idx=split.val_idx,
        val_labels=data.y_val,
        val_scores=val_score,
    )
