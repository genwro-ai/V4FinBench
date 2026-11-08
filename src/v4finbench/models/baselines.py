import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from v4finbench.data.preprocessing import SplitData, prepare_split
from v4finbench.data.splits import TemporalSplit
from v4finbench.evaluation.protocol import finish_run, positive_score
from v4finbench.evaluation.results import RunResult

MAX_TREES = 5000


def run_baseline(
    df: pd.DataFrame,
    split: TemporalSplit,
    model_name: str,
    config: dict[str, Any],
    random_state: int = 42,
    n_trials: int | None = None,
    output_dir: str | Path | None = None,
    progress: bool = False,
) -> RunResult:
    data = prepare_split(df, split.train_idx, split.val_idx, split.test_idx)
    model_config = config["models"][model_name]
    estimator = model_config.get("estimator", model_name)
    search = model_config.get("search", {})
    fixed = model_config.get("params", {})
    n_trials = trial_budget(model_config, config, n_trials)

    best: dict[str, Any] = {"score": -np.inf}
    trials: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            **fixed,
            **{name: suggest(trial, name, space) for name, space in search.items()},
        }
        start = time.perf_counter()
        model = fit_model(
            estimator, params, data, random_state, config.get("early_stopping_rounds")
        )
        sampling_seconds = getattr(model, "sampling_seconds", 0.0)
        train_seconds = time.perf_counter() - start - sampling_seconds
        start = time.perf_counter()
        val_score = positive_score(model, data.X_val)
        val_inference_seconds = time.perf_counter() - start
        score = average_precision_score(data.y_val, val_score)
        trials.append(
            {
                "params": params,
                "validation_pr_auc": score,
                "sampling_seconds": round(sampling_seconds, 2),
                "train_seconds": round(train_seconds, 2),
                "val_inference_seconds": round(val_inference_seconds, 2),
            }
        )
        if score > best["score"]:
            best.update(score=score, model=model, val_score=val_score, trial=trials[-1])
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = (
        optuna.samplers.GridSampler(grid_space(search), seed=random_state)
        if model_config.get("grid")
        else optuna.samplers.TPESampler(seed=random_state)
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=progress)

    model, selected = best["model"], best["trial"]
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output_dir / f"{model_name}.joblib")
        (output_dir / f"{model_name}.params.json").write_text(
            json.dumps({"params": selected["params"]}, indent=2), encoding="utf-8"
        )
    return finish_run(
        model_name,
        df,
        split,
        data,
        model,
        best["val_score"],
        trials,
        selected,
        {
            "best_params": selected["params"],
            "validation_pr_auc": best["score"],
            "n_trials": n_trials,
            "sampling_seconds": selected["sampling_seconds"],
        },
    )


def grid_space(search: dict[str, Any]) -> dict[str, list[int]]:
    return {name: list(range(len(space["choices"]))) for name, space in search.items()}


def trial_budget(
    model_config: dict[str, Any], config: dict[str, Any], n_trials: int | None = None
) -> int:
    search = model_config.get("search", {})
    if not search:
        return 1
    if model_config.get("grid"):
        return int(np.prod([len(v) for v in grid_space(search).values()]))
    return n_trials or model_config.get("n_trials") or config["n_trials"]


def suggest(trial: optuna.Trial, name: str, space: dict[str, Any]) -> Any:
    if "zero_or" in space:
        if trial.suggest_categorical(f"{name}_is_zero", [True, False]):
            return 0.0
        space = space["zero_or"]
    if "choices" in space:
        index = trial.suggest_categorical(name, list(range(len(space["choices"]))))
        return space["choices"][index]
    low, high, log = space["low"], space["high"], space.get("log", False)
    if isinstance(low, int) and isinstance(high, int):
        return trial.suggest_int(name, low, high, step=space.get("step", 1), log=log)
    return trial.suggest_float(name, low, high, log=log)


def fit_model(
    estimator: str,
    params: dict[str, Any],
    data: SplitData,
    random_state: int,
    early_stopping_rounds: int | None,
):
    X, y, X_val, y_val = data.X_train, data.y_train, data.X_val, data.y_val
    if estimator == "logistic_regression":
        return LogisticRegression(
            max_iter=1000, random_state=random_state, **params
        ).fit(X, y)
    if estimator == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=MAX_TREES,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=random_state,
            **params,
        )
        return model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
    if estimator == "lightgbm":
        from lightgbm import LGBMClassifier, early_stopping

        model = LGBMClassifier(
            n_estimators=MAX_TREES,
            metric="average_precision",
            subsample_freq=1,
            deterministic=True,
            force_row_wise=True,
            n_jobs=-1,
            verbosity=-1,
            random_state=random_state,
            **params,
        )
        return model.fit(
            X,
            y,
            eval_set=[(X_val, y_val)],
            callbacks=[early_stopping(early_stopping_rounds, verbose=False)],
        )
    if estimator == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            iterations=MAX_TREES,
            eval_metric="PRAUC",
            od_type="Iter",
            od_wait=early_stopping_rounds,
            use_best_model=True,
            bootstrap_type="Bayesian",
            verbose=False,
            allow_writing_files=False,
            random_seed=random_state,
            **params,
        )
        return model.fit(X, y, eval_set=(X_val, y_val))
    if estimator == "tabm":
        from pytabkit import TabM_D_Classifier

        model = TabM_D_Classifier(random_state=random_state, **params)
        return model.fit(X, y, X_val, y_val)
    if estimator in ("tabpfn", "tabicl"):
        from v4finbench.models.foundation.in_context import fit_in_context

        return fit_in_context(estimator, params, X, y, random_state)
    raise ValueError(f"Unknown estimator: {estimator}")
