import numpy as np
import pandas as pd

from v4finbench.data.schema import FIRM_COL, TARGET_COL, TERMINAL_YEAR, YEAR_COL

LIQUIDITY = "Current_assets/short_term_liabilities"
SHORT_TERM_LIABILITIES = "Short_term_liabilities/total_assets"


def distress_status(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    liquidity = df[LIQUIDITY].to_numpy(dtype=float)
    # the ratio is missing when short-term liabilities are zero: infinite liquidity
    if SHORT_TERM_LIABILITIES in df:
        no_liabilities = df[SHORT_TERM_LIABILITIES].to_numpy(dtype=float) == 0
        liquidity = np.where(np.isnan(liquidity) & no_liabilities, np.inf, liquidity)
    values = np.column_stack(
        [
            df["Equity/total_assets"].to_numpy(dtype=float),
            df["EBITDA/total_assets"].to_numpy(dtype=float),
            liquidity,
        ]
    )
    known = ~np.isnan(values)
    meets = np.column_stack([values[:, 0] < 0, values[:, 1] < 0, values[:, 2] <= 0.6])
    distressed = (known & meets).all(axis=1)
    unknown = ~distressed & ~(known & ~meets).any(axis=1)
    return distressed, unknown


def create_horizon_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    duplicated = df.duplicated([FIRM_COL, YEAR_COL])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicated firm-year rows")

    firm = df[FIRM_COL]
    year = df[YEAR_COL].to_numpy()
    distressed, unknown = distress_status(df)

    last_year = df.groupby(firm)[YEAR_COL].transform("max").to_numpy()
    is_last = year == last_year

    def final(flag: np.ndarray) -> np.ndarray:
        return (
            pd.Series(flag & is_last, index=df.index)
            .groupby(firm)
            .transform("any")
            .to_numpy()
        )

    final_distressed, final_unknown = final(distressed), final(unknown)
    target_year = year + horizon

    positive = (
        final_distressed & (last_year < TERMINAL_YEAR) & (target_year == last_year)
    )
    negative = (target_year < last_year) | (
        (target_year == last_year) & ~final_distressed & ~final_unknown
    )

    labeled = df.loc[positive | negative].copy()
    labeled[TARGET_COL] = positive[positive | negative].astype(np.int8)
    return labeled.reset_index(drop=True)
