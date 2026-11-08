import json

import pandas as pd

from v4finbench.evaluation.results import RunResult


def test_write_scores_stores_validation_and_test_rows(tmp_path) -> None:
    import numpy as np

    from v4finbench.evaluation.results import write_scores

    df = pd.DataFrame({"emis_id": [1, 2, 3, 4], "country": [0, 0, 1, 1]})
    result = RunResult(
        "m",
        1,
        2015,
        0.5,
        {"threshold": 0.5},
        test_idx=np.array([2, 3]),
        test_labels=np.array([0, 1]),
        test_scores=np.array([0.2, 0.9]),
        unseen_firm=np.array([False, True]),
        val_idx=np.array([0, 1]),
        val_labels=np.array([1, 0]),
        val_scores=np.array([0.7, 0.1]),
    )
    scores = pd.read_parquet(write_scores(tmp_path / "m.parquet", result, df))

    assert scores.groupby("split")["row_idx"].apply(list).to_dict() == {
        "test": [2, 3],
        "val": [0, 1],
    }
    assert scores["y_pred"].tolist() == [True, False, False, True]


def test_results_are_reused_only_when_provenance_matches(tmp_path) -> None:
    from v4finbench.evaluation.results import is_current, provenance

    data = tmp_path / "labels.parquet"
    data.write_bytes(b"labels")
    expected = provenance({"C": 1.0}, data)
    path = tmp_path / "m.metrics.json"
    assert not is_current(path, expected)

    path.write_text(json.dumps({"provenance": expected}))
    assert is_current(path, expected)
    assert not is_current(path, provenance({"C": 2.0}, data))


def test_changed_data_invalidates_results(tmp_path) -> None:
    from v4finbench.evaluation.results import is_current, provenance

    first, second = tmp_path / "a.parquet", tmp_path / "b.parquet"
    first.write_bytes(b"labels")
    second.write_bytes(b"other labels")
    path = tmp_path / "m.metrics.json"
    path.write_text(json.dumps({"provenance": provenance({"C": 1.0}, first)}))

    assert not is_current(path, provenance({"C": 1.0}, second))
    path.write_text(json.dumps({}))
    assert not is_current(path, provenance({"C": 1.0}, first))
