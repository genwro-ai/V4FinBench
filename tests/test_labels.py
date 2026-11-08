import pandas as pd
import pytest

from v4finbench.data.labels import create_horizon_labels

DISTRESSED = (-0.5, -0.5, 0.3)
HEALTHY = (0.5, 0.5, 2.0)


def _panel(firms: dict[str, dict[int, tuple[float, float, float]]]) -> pd.DataFrame:
    rows = [
        {
            "emis_id": firm,
            "year": year,
            "Equity/total_assets": equity,
            "EBITDA/total_assets": ebitda,
            "Current_assets/short_term_liabilities": current_ratio,
        }
        for firm, reports in firms.items()
        for year, (equity, ebitda, current_ratio) in reports.items()
    ]
    return pd.DataFrame(rows)


def _labels(df: pd.DataFrame, horizon: int) -> dict[tuple[str, int], int]:
    labeled = create_horizon_labels(df, horizon)
    return {
        (row.emis_id, row.year): row.main_label
        for row in labeled.itertuples(index=False)
    }


def test_final_distressed_report_is_the_event() -> None:
    df = _panel({"d": {2016: HEALTHY, 2017: HEALTHY, 2018: DISTRESSED}})

    assert _labels(df, 1) == {("d", 2016): 0, ("d", 2017): 1}
    assert _labels(df, 2) == {("d", 2016): 1}


def test_gap_does_not_shift_positive_onto_another_year() -> None:
    df = _panel({"d": {2014: HEALTHY, 2015: HEALTHY, 2017: HEALTHY, 2018: DISTRESSED}})

    assert _labels(df, 1) == {("d", 2014): 0, ("d", 2015): 0, ("d", 2017): 1}
    assert _labels(df, 2) == {("d", 2014): 0, ("d", 2015): 0}
    assert _labels(df, 3) == {("d", 2014): 0, ("d", 2015): 1}


def test_composite_criterion_requires_all_three_conditions() -> None:
    df = _panel({"p": {2019: HEALTHY, 2020: (0.1, -0.5, 0.3)}})

    assert _labels(df, 1) == {("p", 2019): 0}


def test_firm_still_reporting_in_terminal_year_has_no_event() -> None:
    df = _panel({"o": {2019: DISTRESSED, 2020: DISTRESSED, 2021: DISTRESSED}})

    assert _labels(df, 1) == {("o", 2019): 0}


def test_healthy_terminal_report_is_a_resolved_negative() -> None:
    df = _panel({"o": {2020: HEALTHY, 2021: HEALTHY}})

    assert _labels(df, 1) == {("o", 2020): 0}


def test_healthy_exit_is_censored() -> None:
    df = _panel({"c": {2015: HEALTHY, 2016: HEALTHY}})

    assert _labels(df, 1) == {("c", 2015): 0}
    assert _labels(df, 2) == {}


def test_final_report_with_unknown_status_is_censored() -> None:
    df = _panel({"u": {2016: HEALTHY, 2017: HEALTHY, 2018: (float("nan"), -0.5, 0.3)}})

    assert _labels(df, 1) == {("u", 2016): 0}


def test_known_failing_criterion_resolves_a_missing_one() -> None:
    df = _panel({"r": {2016: HEALTHY, 2017: HEALTHY, 2018: (0.5, float("nan"), 0.3)}})

    assert _labels(df, 1) == {("r", 2016): 0, ("r", 2017): 0}


def test_missing_liquidity_without_short_term_liabilities_is_healthy() -> None:
    df = _panel({"z": {2017: HEALTHY, 2018: (-0.5, -0.5, float("nan"))}})
    df["Short_term_liabilities/total_assets"] = [0.2, 0.0]

    assert _labels(df, 1) == {("z", 2017): 0}
    df["Short_term_liabilities/total_assets"] = [0.2, float("nan")]
    assert _labels(df, 1) == {}


def test_duplicate_firm_years_are_rejected() -> None:
    df = _panel({"d": {2018: HEALTHY}})
    df = pd.concat([df, df])

    with pytest.raises(ValueError, match="duplicated"):
        create_horizon_labels(df, 1)


def test_horizon_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        create_horizon_labels(_panel({"d": {2018: HEALTHY}}), 0)
