from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from v4finbench.data.schema import FIRM_COL, TARGET_COL, YEAR_COL

COLUMNS_TO_DROP = [
    TARGET_COL,
    FIRM_COL,
    "company",
    "industry",
    "link",
    "num",
    "sector_2",
    "sector_3",
    "sector_4",
    "Revenue/employee",
    "Fixed_assets/employee",
    "EBITDA/cash_flow",
    YEAR_COL,
    # firm-level snapshots from data extraction time: look-ahead leakage
    "operational_status",
    "number_of_employees",
]
CATEGORICAL = ["country", "sector_1", "legal_form", "state"]
CLIP_QUANTILE = 0.005


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in COLUMNS_TO_DROP]


def one_hot(X: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    columns = [col for col in CATEGORICAL if col in X]
    dummies = [
        (X[col] == level).astype(float).rename(f"{col}={level:g}")
        for col in columns
        for level in sorted(train[col].dropna().unique())
    ]
    return pd.concat([X.drop(columns=columns), *dummies], axis=1)


def prepare_split(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> SplitData:
    X = df[feature_columns(df)].astype(float)
    n_missing = X.isna().sum(axis=1).rename("n_missing")
    X = pd.concat([one_hot(X, X.iloc[train_idx]), n_missing], axis=1)
    y = df[TARGET_COL].to_numpy(dtype=int)

    X_train = X.iloc[train_idx]
    continuous = X.columns[X_train.nunique() > 2]
    X[continuous] = X[continuous].clip(
        X_train[continuous].quantile(CLIP_QUANTILE),
        X_train[continuous].quantile(1 - CLIP_QUANTILE),
        axis=1,
    )
    X = X.loc[:, X.iloc[train_idx].nunique() > 1]
    X_train = X.iloc[train_idx]
    medians = X_train.median()
    scaler = StandardScaler().fit(X_train.fillna(medians))

    def transform(idx: np.ndarray) -> pd.DataFrame:
        part = X.iloc[idx].fillna(medians)
        return pd.DataFrame(scaler.transform(part), columns=X.columns)

    return SplitData(
        X_train=transform(train_idx),
        y_train=y[train_idx],
        X_val=transform(val_idx),
        y_val=y[val_idx],
        X_test=transform(test_idx),
        y_test=y[test_idx],
    )
