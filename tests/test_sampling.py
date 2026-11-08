import numpy as np

from v4finbench.models.foundation.sampling import (
    SamplingConfig,
    apply_sampling,
    stratified_subsample,
)

X = np.arange(1000, dtype=float).reshape(-1, 1)
Y = np.array([1] * 30 + [0] * 970)


def test_no_sampling_keeps_every_row() -> None:
    _, y_sampled = apply_sampling(X, Y, SamplingConfig(strategy="none"))

    assert len(y_sampled) == 1000 and int(y_sampled.sum()) == 30


def test_undersampling_reaches_requested_ratio() -> None:
    config = SamplingConfig(strategy="undersample", minority_to_majority_ratio=0.5)
    _, y_sampled = apply_sampling(X, Y, config)

    assert int(y_sampled.sum()) == 30 and int((y_sampled == 0).sum()) == 60


def test_fill_keeps_every_positive_up_to_the_row_budget() -> None:
    _, y_sampled = apply_sampling(X, Y, SamplingConfig(strategy="fill", max_rows=200))

    assert len(y_sampled) == 200 and int(y_sampled.sum()) == 30


def test_max_rows_keeps_the_class_ratio() -> None:
    _, y_sampled = apply_sampling(X, Y, SamplingConfig(strategy="none", max_rows=100))

    assert len(y_sampled) == 100 and int(y_sampled.sum()) == 3


def test_sampled_rows_are_real_rows_and_seeded() -> None:
    config = SamplingConfig(strategy="undersample", random_state=3)
    first, _ = apply_sampling(X, Y, config)
    second, _ = apply_sampling(X, Y, config)

    np.testing.assert_array_equal(first, second)
    assert set(first.ravel()) <= set(X.ravel())


def test_stratified_subsample_keeps_class_ratio() -> None:
    keep = stratified_subsample(Y, 100, np.random.default_rng(0))

    assert len(keep) == 100 and int(Y[keep].sum()) == 3
