import numpy as np
import pandas as pd
import pytest

from v4finbench.data.preprocessing import feature_columns, prepare_split


def test_feature_columns_exclude_ids_time_and_leaky_columns() -> None:
    df = pd.DataFrame(
        columns=[
            "emis_id",
            "company",
            "year",
            "operational_status",
            "feature",
            "main_label",
        ]
    )

    assert feature_columns(df) == ["feature"]


def test_prepare_split_fits_imputation_and_scaling_on_training_rows() -> None:
    df = pd.DataFrame(
        {"x": [0.0, None, 2.0, None, 100.0], "main_label": [0, 1, 0, 1, 1]}
    )
    data = prepare_split(df, np.array([0, 1, 2]), np.array([3]), np.array([4]))

    assert data.X_train["x"].tolist() == pytest.approx([-(1.5**0.5), 0.0, 1.5**0.5])
    assert data.X_val["x"].tolist() == [0.0]
    assert data.y_test.tolist() == [1]


def test_one_hot_missing_count_and_constant_columns() -> None:
    df = pd.DataFrame(
        {
            "country": [0, 1, 0, 2, 1],
            "x": [1.0, None, 3.0, None, 5.0],
            "constant": [7.0, 7.0, 7.0, 1.0, 1.0],
            "main_label": [0, 1, 0, 1, 1],
        }
    )
    data = prepare_split(df, np.array([0, 1, 2]), np.array([3]), np.array([4]))

    assert "constant" not in data.X_train
    assert {"country=0", "country=1", "n_missing"} <= set(data.X_train)
    assert "country=2" not in data.X_train
    raw = data.X_val[["country=0", "country=1"]].to_numpy()
    assert (raw == data.X_train[["country=0", "country=1"]].min().to_numpy()).all()


def test_continuous_features_are_clipped_at_training_percentiles() -> None:
    train = np.arange(1000, dtype=float)
    df = pd.DataFrame({"x": [*train, 1e9], "main_label": [i % 2 for i in range(1001)]})
    data = prepare_split(df, np.arange(1000), np.array([0]), np.array([1000]))

    assert data.X_test["x"].iloc[0] == pytest.approx(data.X_train["x"].max())


def test_binary_columns_are_not_clipped() -> None:
    flag = [1.0] + [0.0] * 999
    df = pd.DataFrame(
        {"flag": [*flag, 1.0], "main_label": [i % 2 for i in range(1001)]}
    )
    data = prepare_split(df, np.arange(1000), np.array([0]), np.array([1000]))

    assert data.X_test["flag"].iloc[0] == pytest.approx(data.X_train["flag"].max())
