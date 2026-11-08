from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from v4finbench.data.schema import TARGET_COL, TERMINAL_YEAR, YEAR_COL

MAIN_EVENT_YEARS = (2018, 2019, 2020)
TRACKS = ("main", "full")


def in_track(horizon: int, test_year: int, track: str) -> bool:
    if track == "full":
        return True
    if track == "main":
        return test_year + horizon in MAIN_EVENT_YEARS
    raise ValueError(f"Unknown track {track!r}; expected one of {TRACKS}")


def in_track_rows(frame: pd.DataFrame, track: str) -> pd.DataFrame:
    keep = [
        in_track(h, y, track)
        for h, y in zip(frame["horizon"], frame["test_year"], strict=True)
    ]
    return frame[keep]


@dataclass(frozen=True)
class SplitConfig:
    first_test_year: int = 2013
    last_test_year: int = TERMINAL_YEAR - 1
    val_n_years: int = 2


@dataclass(frozen=True)
class TemporalSplit:
    horizon: int
    test_year: int
    train_idx: np.ndarray = field(repr=False)
    val_idx: np.ndarray = field(repr=False)
    test_idx: np.ndarray = field(repr=False)


def evaluation_years(horizon: int, config: SplitConfig | None = None) -> range:
    config = config or SplitConfig()
    # events can only fall before the terminal year
    last = min(config.last_test_year, TERMINAL_YEAR - 1 - horizon)
    return range(config.first_test_year, last + 1)


def temporal_splits(
    df: pd.DataFrame,
    horizon: int,
    config: SplitConfig | None = None,
) -> list[TemporalSplit]:
    config = config or SplitConfig()
    years = df[YEAR_COL].to_numpy()
    y = df[TARGET_COL].to_numpy()

    splits = []
    for test_year in evaluation_years(horizon, config):
        pool = years + horizon <= test_year
        pool_years = np.unique(years[pool])
        if len(pool_years) <= config.val_n_years:
            raise ValueError(
                f"h={horizon}, test_year={test_year}: only {len(pool_years)} "
                f"pool years for a {config.val_n_years}-year validation window"
            )
        first_val_year = pool_years[-config.val_n_years]
        split = TemporalSplit(
            horizon=horizon,
            test_year=test_year,
            train_idx=np.flatnonzero(pool & (years < first_val_year)),
            val_idx=np.flatnonzero(pool & (years >= first_val_year)),
            test_idx=np.flatnonzero(years == test_year),
        )
        for name, idx in [
            ("train", split.train_idx),
            ("val", split.val_idx),
            ("test", split.test_idx),
        ]:
            if not y[idx].any() or y[idx].all():
                raise ValueError(
                    f"h={horizon}, test_year={test_year}: {name} has one class only"
                )
        splits.append(split)
    return splits


def get_split(
    df: pd.DataFrame,
    horizon: int,
    test_year: int,
    config: SplitConfig | None = None,
) -> TemporalSplit:
    for split in temporal_splits(df, horizon, config):
        if split.test_year == test_year:
            return split
    raise ValueError(f"No split for h={horizon}, test_year={test_year}")
