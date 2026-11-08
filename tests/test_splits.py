import pandas as pd
import pytest

from v4finbench.data.splits import (
    SplitConfig,
    evaluation_years,
    get_split,
    in_track,
    temporal_splits,
)


def _frame(first_year: int, last_year: int = 2013) -> pd.DataFrame:
    rows = [
        (year, label) for year in range(first_year, last_year + 1) for label in (0, 1)
    ]
    return pd.DataFrame(rows, columns=["year", "main_label"])


def _years(df: pd.DataFrame, idx) -> set[int]:
    return set(df["year"].to_numpy()[idx].tolist())


def test_walk_forward_layout(
    labeled_frame: pd.DataFrame, small_splits: SplitConfig
) -> None:
    split = get_split(labeled_frame, 1, 2012, small_splits)

    assert _years(labeled_frame, split.test_idx) == {2012}
    assert _years(labeled_frame, split.val_idx) == {2010, 2011}
    assert _years(labeled_frame, split.train_idx) == {2008, 2009}


def test_outcomes_must_fall_by_the_test_year(small_splits: SplitConfig) -> None:
    df = _frame(2004)
    split = get_split(df, 2, 2012, small_splits)

    assert _years(df, split.val_idx) == {2009, 2010}
    assert max(_years(df, split.train_idx)) == 2008


def test_test_years_stop_where_outcomes_end() -> None:
    assert list(evaluation_years(1)) == list(range(2013, 2020))
    assert list(evaluation_years(5)) == [2013, 2014, 2015]


def test_single_class_split_fails_loudly(small_splits: SplitConfig) -> None:
    df = _frame(2004)
    df.loc[df["year"] == 2013, "main_label"] = 0

    with pytest.raises(ValueError, match="one class"):
        temporal_splits(df, 1, small_splits)


def test_main_track_selects_event_years_2018_to_2020() -> None:
    assert in_track(1, 2017, "main") and in_track(5, 2015, "main")
    assert not in_track(3, 2013, "main") and not in_track(1, 2019 + 1, "main")
    assert in_track(3, 2013, "full")
