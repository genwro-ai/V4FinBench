import time
from typing import Any

import numpy as np
from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier

from v4finbench.models.foundation.sampling import SamplingConfig, apply_sampling

ESTIMATORS = {"tabpfn": TabPFNClassifier, "tabicl": TabICLClassifier}
PREDICT_CHUNK_ROWS = 50_000


class InContextModel:
    def __init__(self, models: list, sampling_seconds: float = 0.0):
        self.models = models
        self.sampling_seconds = sampling_seconds

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return np.mean(
            [
                np.vstack(
                    [
                        model.predict_proba(X[start : start + PREDICT_CHUNK_ROWS])
                        for start in range(0, len(X), PREDICT_CHUNK_ROWS)
                    ]
                )
                for model in self.models
            ],
            axis=0,
        )


def fit_in_context(
    estimator: str, params: dict[str, Any], X, y, random_state: int
) -> InContextModel:
    params = dict(params)
    params |= params.pop("context", {})
    sampling = {
        "strategy": params.pop("sampling", "none"),
        "minority_to_majority_ratio": params.pop(
            "ratio", SamplingConfig.minority_to_majority_ratio
        ),
        "max_rows": params.pop("max_rows", None),
    }
    bags = params.pop("bags", 1)
    if estimator == "tabpfn":
        params.setdefault("ignore_pretraining_limits", True)

    X = np.asarray(X, dtype=np.float32)
    models, sampling_seconds = [], 0.0
    for bag in range(bags):
        start = time.perf_counter()
        X_context, y_context = apply_sampling(
            X,
            y,
            SamplingConfig(random_state=random_state + bag, **sampling),
        )
        sampling_seconds += time.perf_counter() - start
        model = ESTIMATORS[estimator](random_state=random_state, **params)
        models.append(model.fit(X_context, y_context))
    return InContextModel(models, sampling_seconds)
