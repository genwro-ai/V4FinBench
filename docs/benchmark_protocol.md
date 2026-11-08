# Benchmark Protocol

## Observations

Each row is a firm-year: the financial statements of firm `f` (identified by
`emis_id`) for fiscal year `t`. Firms can skip reporting years, so a firm's
history may have gaps.

## Distress event

A firm has a distress event in year `E` when its final report is filed in
`E < 2021` and meets all three conditions:

```text
Equity/total_assets < 0
EBITDA/total_assets < 0
Current_assets/short_term_liabilities <= 0.6
```

Firms still reporting in 2021, the last panel year, have no observed event.

A report's distress status can be unknown when criteria are missing. A missing
current ratio with `Short_term_liabilities/total_assets == 0` counts as
infinite liquidity (the criterion is not met). Otherwise a missing criterion
leaves the status unknown, unless a known criterion already fails, in which
case the report is not distressed.

## Horizon labels

For horizon `h ∈ {1, …, 5}`, a row from year `t` has target year `s = t + h`.
Horizons are calendar years, so reporting gaps never move a label onto another
year. One file is built per horizon: `company_years_h{h}.parquet`.

A row is positive when `E == s`. Rows with `t < E < s` and rows at or after the
event (`t >= E`) are dropped. A row is negative when the firm is known not to have had its event by `s`: it
reported after `s`, or its report for `s` does not meet the distress criterion.

Rows whose outcome at `s` was never observed are dropped:

- `s > 2021`, beyond the panel;
- `s == 2021` when the firm's 2021 report meets the distress criterion, since it
  may or may not be the final report;
- censored rows, where the firm stopped reporting without distress before `s`;
- rows with `s` equal to the year of the firm's final report when that report's
  distress status is unknown.

## Tasks and walk-forward splits

A task is a prediction origin `Y` (the end of fiscal year `Y`) and a horizon
`h`: using everything observable by the end of `Y`, predict distress in year
`Y + h` for the firms reporting in `Y`. Each task has its own split, computed
from the horizon file on demand (`v4finbench.data.splits.temporal_splits`):

- **test**: all rows from year `Y`;
- **pool**: all rows with outcome year `t + h <= Y`, with their final labels;
- **validation**: the two most recent years in the pool;
- **train**: all earlier pool rows (an expanding window from 2006).

This follows the expanding-train, rolling-validation design of Gu, Kelly and Xiu
(2020). Model parameters are fit on training years only; validation selects
hyperparameters and the decision threshold. Training and validation rows carry
their final labels from the full panel, the same way test labels are built.
Some negatives are therefore confirmed by filings after `Y` (the firm reported
again later); features never use data after `t`.

Events can only fall before 2021, so test years run from 2013 to `2020 - h`,
which gives 25 tasks. A split with a single class in train, validation or test
raises an error. `scripts/build_temporal_splits.py` prints the grid and writes
`cells.txt` and `tasks_h{h}.parquet`, which list each task's train, validation
and test rows by (`emis_id`, `year`).

## Tracks

- **Main** (15 tasks): event years `Y + h` in 2018–2020, i.e. test years
  2017–2019 for `h = 1` down to 2013–2015 for `h = 5`. Every horizon is scored
  on the same failures, and the event years 2016–2017, which the Poland 2016
  coverage gap distorts, are avoided. This is the headline evaluation.
- **Full** (25 tasks): all tasks, for performance over time and robustness.

Runners compute all 25 tasks; tracks are applied only when summarizing
(`scripts/evaluate.py`, `scripts/time_models.py`).

The same firm can appear in training and test, as it would for a deployed
model. Score files flag test rows of firms absent from training
(`unseen_firm`), so seen/unseen metrics can be derived from them.

## Features and preprocessing

Not used as features: identifiers and free text (`emis_id`, `company`,
`industry`, `link`, `num`, `sector_2..4`), degenerate ratios
(`Revenue/employee`, `Fixed_assets/employee`, `EBITDA/cash_flow`), `year`,
`operational_status` and `number_of_employees`. The last two are firm-level snapshots taken at data extraction (they change over time for
only 154 and 4,128 of 203,900 firms), so they carry information from after
every test year.

Every model gets the same matrix, built per split
(`v4finbench.data.preprocessing.prepare_split`):

- `country`, `sector_1`, `legal_form` and `state` are one-hot encoded with the
  levels seen in training; NAICS codes stay numeric;
- `n_missing` counts the missing raw features of each row;
- columns constant or all-missing in the training rows are dropped;
- continuous columns (more than two distinct training values) are clipped at
  the training 0.5% and 99.5% percentiles;
- missing values are imputed with training medians, then all columns are
  standardized with a scaler fit on the training rows.

## Metrics

Each model scores its validation and test years; score files keep both
(`split` column), and the summary uses the test rows. The decision threshold maximizes F1 on the
validation years and is applied unchanged to the test year. Metrics are pooled
over a track's tasks for each model and horizon:

- **ROC-AUC (primary), country-stratified**: the probability that a distressed
  firm is ranked above a healthy firm from the same country and test year,
  computed from all such pairs over the track's tasks (covariate-adjusted ROC;
  Janes and Pepe, 2008). It never compares scores of separately trained yearly
  models (Forman and Scholz, 2010) or across countries, whose share of each test
  year is an artifact of EMIS coverage.
- **Recall at 1% and 0.1% FPR**, stratified the same way: the share of
  distressed firms caught when, in each country and year, the alert threshold
  flags that fraction of healthy firms.
- **PR-AUC** (average precision) per task, averaged over tasks; the base rate is
  about 0.25–0.6%.
- **Pooled ROC-AUC** per task, averaged over tasks, for comparison with prior
  work.
- **Precision, recall, F1** from true positives, false positives and false
  negatives summed over tasks.

Uncertainty comes from a firm-clustered bootstrap: firms are resampled with
replacement (all their test rows together) and the metrics recomputed, giving
95% percentile intervals. Paired differences between models use the same
resamples. All compared models must cover the same tasks.

## Models and tuning

Baselines: logistic regression, XGBoost, LightGBM, CatBoost and TabM (through
`pytabkit`).

For every split, logistic regression and the gradient-boosted models get 40
Optuna (TPE) trials over the search spaces in `configs/baselines/standard.yaml`.
Gradient-boosted models train up to 5,000 trees with early stopping on the
validation years (patience 200); LightGBM runs with `deterministic=True` and
`force_row_wise=True`. TabM (`tabm-mini`, k = 32, piecewise-linear embeddings,
batch size 1024) gets 20 trials over the default space of Gorishniy et al.
(2025), as in pytabkit's `TabM_HPO`, and early-stops on validation ROC-AUC.
Trials are compared on validation PR-AUC, which emphasizes the top of the risk
ranking where an early-warning list is acted on (Saito and Rehmsmeier, 2015;
McDermott et al., 2024). The decision threshold of the selected model
maximizes validation F1.

## Foundation models

TabPFN-3.5 and TabICL v2 are evaluated in context, with a sample of the training
set as context, at two levels:

- `*_default`: a stratified random sample of 100k rows at the natural class
  ratio;
- `*_tuned`: the context is chosen per task on validation PR-AUC (a grid over
  six options) from: the default sample; random undersampling to a
  minority-to-majority ratio of 0.1 or 0.3; `fill` (every positive plus random
  negatives up to 100k rows); and bagged undersampling at 0.1 or 0.3 (8
  contexts with different seeds, scores averaged).

Every context is capped at 100k rows by a stratified random sample that keeps
its class ratio. Model settings are the library defaults, except that TabPFN
runs with `ignore_pretraining_limits=True`.

Fine-tuning is deferred. The code (`scripts/finetune_foundation.py`) trains on
the `sample` or undersampled (ratio 0.3) training set in batches of 10k rows for
up to 10 epochs, with early stopping on validation ROC-AUC (patience 3); among
learning rates 1e-5, 3e-5 and 1e-4 the run with the best validation PR-AUC is
kept, together with its best-epoch weights, or the pretrained weights if no
epoch beats them.

## Sampling

`v4finbench.models.foundation.sampling` implements `none`, `undersample` and
`fill`, each followed by the 100k-row stratified cap.
