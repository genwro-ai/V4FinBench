import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from tabicl import FinetunedTabICLClassifier
from tabpfn.finetuning import FinetunedTabPFNClassifier

from v4finbench.data.preprocessing import prepare_split
from v4finbench.data.splits import TemporalSplit
from v4finbench.evaluation.protocol import finish_run, positive_score
from v4finbench.evaluation.results import RunResult
from v4finbench.models.foundation.in_context import InContextModel
from v4finbench.models.foundation.sampling import (
    SamplingConfig,
    apply_sampling,
)

SAMPLING_NAMES = {
    "none": "sample",
    "undersample": "undersample",
}


def torch_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def finetuned_model_name(estimator: str, sampling: str) -> str:
    return f"{estimator}_finetuned_{SAMPLING_NAMES[sampling]}"


class TabICLFinetuner(FinetunedTabICLClassifier):
    # TabICL rewrites best.ckpt with epoch=epochs after training, so the best
    # epoch is taken from the in-loop saves instead.
    def fit(self, *args, **kwargs):
        self.best_saves_ = []
        return super().fit(*args, **kwargs)

    def _save_checkpoint(self, *, epoch, is_best, **kwargs):
        if is_best:
            self.best_saves_.append(epoch)
        super()._save_checkpoint(epoch=epoch, is_best=is_best, **kwargs)

    @property
    def best_epoch_(self) -> int:
        return self.best_saves_[-2] if len(self.best_saves_) > 1 else 0


def make_finetuner(
    estimator: str, learning_rate: float, config: dict[str, Any], random_state: int
):
    device = str(torch_device(config.get("device", "auto")))
    if estimator == "tabpfn":
        return FinetunedTabPFNClassifier(
            device=device,
            epochs=config["epochs"],
            learning_rate=learning_rate,
            early_stopping=True,
            early_stopping_patience=config["patience"],
            n_finetune_ctx_plus_query_samples=config["batch_rows"],
            eval_metric=config["eval_metric"],
            save_checkpoint_interval=None,
            random_state=random_state,
        )
    if estimator == "tabicl":
        return TabICLFinetuner(
            device=device,
            epochs=config["epochs"],
            learning_rate=learning_rate,
            early_stopping=True,
            patience=config["patience"],
            max_data_size=config["batch_rows"],
            n_estimators_finetune=1,
            eval_metric=config["eval_metric"],
            save_interval=0,
            random_state=random_state,
        )
    raise ValueError(f"Unknown estimator: {estimator}")


def best_checkpoint(model, run_dir: Path) -> tuple[int, str]:
    if isinstance(model, TabICLFinetuner):
        epoch = model.best_epoch_
        return epoch, str(run_dir / "best.ckpt") if epoch else "pretrained"
    checkpoints = list(run_dir.glob("checkpoint_*_best.pth"))
    if not checkpoints:
        return 0, "pretrained"
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    return int(checkpoint["epoch"]), str(checkpoints[0])


def run_finetune(
    df: pd.DataFrame,
    split: TemporalSplit,
    estimator: str,
    sampling: str,
    config: dict[str, Any],
    output_dir: str | Path,
    random_state: int = 42,
) -> RunResult:
    output_dir = Path(output_dir)
    data = prepare_split(df, split.train_idx, split.val_idx, split.test_idx)
    start = time.perf_counter()
    X_train, y_train = apply_sampling(
        np.asarray(data.X_train, dtype=np.float32),
        data.y_train,
        SamplingConfig(
            strategy=sampling,
            minority_to_majority_ratio=config["ratio"],
            random_state=random_state,
            max_rows=config.get("max_rows"),
        ),
    )
    sampling_seconds = time.perf_counter() - start
    X_val = np.asarray(data.X_val, dtype=np.float32)

    best: dict[str, Any] = {"score": -np.inf}
    trials: list[dict[str, Any]] = []
    for learning_rate in config["learning_rates"]:
        run_dir = output_dir / f"lr{learning_rate:g}"
        shutil.rmtree(run_dir, ignore_errors=True)
        finetuner = make_finetuner(estimator, learning_rate, config, random_state)
        start = time.perf_counter()
        finetuner.fit(
            X_train, y_train, X_val=X_val, y_val=data.y_val, output_dir=run_dir
        )
        train_seconds = time.perf_counter() - start
        checkpoint = best_checkpoint(finetuner, run_dir)
        model = InContextModel([finetuner])
        start = time.perf_counter()
        val_score = positive_score(model, X_val)
        val_inference_seconds = time.perf_counter() - start
        score = average_precision_score(data.y_val, val_score)
        trials.append(
            {
                "learning_rate": learning_rate,
                "validation_pr_auc": score,
                "best_epoch": checkpoint[0],
                "train_seconds": round(train_seconds, 2),
                "val_inference_seconds": round(val_inference_seconds, 2),
            }
        )
        if score > best["score"]:
            if "run_dir" in best:
                shutil.rmtree(best["run_dir"], ignore_errors=True)
            best = {
                "score": score,
                "model": model,
                "learning_rate": learning_rate,
                "run_dir": run_dir,
                "val_score": val_score,
                "checkpoint": checkpoint,
                "trial": trials[-1],
            }
        else:
            shutil.rmtree(run_dir, ignore_errors=True)

    return finish_run(
        finetuned_model_name(estimator, sampling),
        df,
        split,
        data,
        best["model"],
        best["val_score"],
        trials,
        best["trial"],
        {
            "learning_rate": best["learning_rate"],
            "best_epoch": best["checkpoint"][0],
            "validation_pr_auc": best["score"],
            "weights": best["checkpoint"][1],
            "n_train_rows": int(len(y_train)),
            "sampling_seconds": round(sampling_seconds, 2),
        },
    )
