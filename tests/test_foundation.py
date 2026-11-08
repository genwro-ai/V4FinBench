import numpy as np
import pytest
import torch

from v4finbench.models.baselines import run_baseline
from v4finbench.models.foundation.finetune import (
    TabICLFinetuner,
    best_checkpoint,
    finetuned_model_name,
)


def test_finetuned_model_names() -> None:
    assert finetuned_model_name("tabpfn", "none") == "tabpfn_finetuned_sample"
    assert (
        finetuned_model_name("tabicl", "undersample") == "tabicl_finetuned_undersample"
    )


def test_best_checkpoint_falls_back_to_pretrained(tmp_path) -> None:
    assert best_checkpoint(None, tmp_path) == (0, "pretrained")
    torch.save({"epoch": 3}, tmp_path / "checkpoint_10K_best.pth")
    assert best_checkpoint(None, tmp_path) == (
        3,
        str(tmp_path / "checkpoint_10K_best.pth"),
    )


@pytest.mark.parametrize(
    ("saves", "expected"), [([10], 0), ([2, 5, 10], 5), ([10, 10], 10)]
)
def test_tabicl_best_epoch_ignores_final_save(tmp_path, saves, expected) -> None:
    finetuner = TabICLFinetuner()
    finetuner.best_saves_ = saves
    path = str(tmp_path / "best.ckpt") if expected else "pretrained"
    assert best_checkpoint(finetuner, tmp_path) == (expected, path)


@pytest.mark.parametrize(
    "context",
    [
        {"sampling": "none"},
        {"sampling": "fill"},
        {"sampling": "undersample", "bags": 2},
    ],
)
def test_in_context_tabpfn(torch_module, labeled_frame, split_2012, context) -> None:
    config = {
        "n_trials": 1,
        "models": {
            "m": {
                "estimator": "tabpfn",
                "params": {**context, "ratio": 0.5, "device": "cpu"},
            }
        },
    }
    result = run_baseline(labeled_frame, split_2012, "m", config)

    assert result.metrics["roc_auc"] > 0.9
    assert len(result.test_scores) == len(split_2012.test_idx)


def test_bagged_context_averages_member_scores(torch_module, monkeypatch) -> None:
    from sklearn.linear_model import LogisticRegression

    from v4finbench.models.foundation import in_context

    monkeypatch.setitem(in_context.ESTIMATORS, "tabicl", LogisticRegression)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.normal(size=400) > 1.5).astype(int)
    params = {"context": {"sampling": "undersample", "ratio": 0.5, "bags": 3}}
    model = in_context.fit_in_context("tabicl", params, X, y, random_state=0)

    assert len(model.models) == 3
    assert all(m.n_features_in_ == 3 for m in model.models)
    members = [m.predict_proba(X.astype(np.float32)) for m in model.models]
    np.testing.assert_allclose(model.predict_proba(X), np.mean(members, axis=0))
