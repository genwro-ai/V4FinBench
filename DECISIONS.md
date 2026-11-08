# ACIIDS branch: decisions and changes

This note summarizes what changed on the `aciids` branch relative to the
preprint code, and why. Full definitions are in
[docs/benchmark_protocol.md](docs/benchmark_protocol.md).

## Scope

- The Llama-3 QLoRA experiment was removed (code, configs, scripts, Slurm jobs,
  optional dependencies).
- The grouped 5-fold cross-validation was removed; only the chronological
  walk-forward evaluation remains.
- Horizon `h = 0` (current-year distress) was dropped; horizons are `h = 1..5`.
- Foundation models: TabPFN-3.5 (`tabpfn==9.2.0`) and TabICL v2
  (`tabicl==2.2.0`), on all 25 tasks. Contexts and fine-tuning sets are capped
  at 100k rows (a stratified random sample keeping each variant's class
  ratio): with the full training set (up to 574k rows) TabPFN-3.5 did not
  finish a task in 15 minutes, fine-tuning ran out of the A100's 40 GB and
  TabICL exceeded 120 GB of host memory; Athena has only 40 GB A100s. TabPFN
  runs with `ignore_pretraining_limits=True`.
- In context (no training), two levels per model: `*_default`, a random
  100k-row context at the natural class ratio; `*_tuned`, the context chosen
  per task on validation PR-AUC (Optuna `GridSampler`) from: the default
  sample, undersampling to minority:majority 0.1 or 0.3, `fill` (every
  positive plus random negatives up to 100k rows), and bagged undersampling at
  0.1 or 0.3 (8 contexts with different seeds, scores averaged). The context
  grid is the foundation models' tuning; other settings stay at the library
  defaults.
- Prototype undersampling, oversampling, k-means and the sampling cache were
  removed. Prototypes over-represent unusual negatives: k-means centre density
  follows `p^(d/(d+2))`, flatter than the data density `p`. TabICL collapses on
  oversampled contexts, where each positive is repeated 20–259 times; unlike
  TabPFN it has no duplicate-row fingerprinting.
- Fine-tuning is deferred. The code uses the libraries' built-in fine-tuners
  on `sample` or undersampled (0.3) training data (no oversampling: duplicated
  positives would sit in both the context and query of a batch), batches of
  10k rows (TabPFN's default 50k ran out of the A100's 40 GB; TabICL uses one
  ensemble variant per batch for the same reason), up to 10 epochs with early
  stopping on validation ROC-AUC (patience 3), learning rates 1e-5, 3e-5 and
  1e-4, the run with the best validation PR-AUC kept with its best-epoch
  weights (or the pretrained weights if no epoch beats them). TabICL's best
  epoch is read from the in-loop saves, since it rewrites `best.ckpt` after
  training. The old hand-written fine-tuning loop for tabpfn 6.0.6 was removed.
- The bash reproduction scripts and the Kaggle download script were removed.
  `slurm/` holds the Athena setup (`setup.sh`, `athena_env.sh`) and one array
  job (`task.sbatch`, `--array=0-24`, one element per task).
- The country-transfer experiment is out of scope for now.

## Labels

**Firm identifier.** Firms are keyed by `emis_id`. Grouping by `company` name
merged 282 groups of distinct firms with the same name and produced 1,046
duplicate firm-year rows; `emis_id` has none. `emis_id` must stay in the
released files.

**Gap bug (fixed).** The old labels located "the report `h` years before the
final one" by counting rows, not years. 83,124 of 203,900 firms have gaps in
their reporting, so many positives landed on the wrong year:

| h | Misdated positives in the old Kaggle labels |
| --- | --- |
| 1 | 518 / 3,054 (17%) |
| 3 | 748 / 1,896 (39%) |
| 5 | 547 / 1,154 (47%) |

Horizons are now calendar years: a row from year `t` is labeled by the firm's
status in year `s = t + h`.

**Event.** Unchanged: the firm's final report, filed before 2021, has negative
equity, negative EBITDA and a current ratio of at most 0.6.

**Label.** As in the preprint, a row is positive iff the event is in year `s`
("distress exactly `h` years ahead"). An alternative "within `h` years" label
was considered and dropped.

**Dropped rows.**
- `s > 2021` (beyond the panel);
- `s = 2021` when the firm's 2021 report is distressed (it may or may not be
  final);
- rows at or after the event (other than the positive itself);
- **censored rows**, where the firm stopped reporting without distress before
  `s`. Previously these were negatives; they are now always dropped. This
  removes 9–21% of the labelable rows (93.5k at `h = 1`, up to 139k at `h = 4`); about half of all
  firms leave the panel while healthy, which looks like coverage churn rather
  than real outcomes;
- rows whose label depends on a final report with **unknown distress status**
  (see below), like distressed 2021 finals. This affects about 140 firms and
  24–59 rows per horizon; positives are unchanged.

**Unknown status.** A missing current ratio with
`Short_term_liabilities/total_assets == 0` counts as infinite liquidity (not
distressed). Otherwise a missing criterion leaves the status unknown unless a
known criterion already fails.

**Label observation year (removed).** Rows used to store
`label_observed_year`, the first year the label was knowable, and the split
filtered on it. It is gone from labels, splits and features (see Time splits).

**Files.** `company_years_h{h}.parquet` with `h` the actual horizon (the old
Kaggle files were shifted by one). The repository is the source of truth; the
Kaggle dataset will be re-released from it. `verify_labels.py` was removed.

Resulting sizes:

| h | Rows | Positives | Positive rate |
| --- | --- | --- | --- |
| 1 | 902,112 | 2,544 | 0.28% |
| 2 | 771,774 | 1,933 | 0.25% |
| 3 | 656,228 | 1,619 | 0.25% |
| 4 | 561,662 | 1,330 | 0.24% |
| 5 | 475,197 | 1,198 | 0.25% |

## Known data issues

**Country codes.** The released `column_descriptions.md` documents
`country` as 0 = CZ, 1 = HU, 2 = PL, 3 = SK. The EMIS links, company names,
region counts and raw export sizes all show the actual coding is
**0 = PL, 1 = CZ, 2 = SK, 3 = HU**. The code uses the corrected mapping; the
Kaggle documentation must be fixed in the re-release.

**Poland 2016 coverage gap.** The original EMIS Excel export for Poland 2016
(`PL 2016 ID wsk.xlsx`, April 2023) contains financials for only 9,960
companies, against 39,208 (2014), 34,744 (2015), 57,636 (2017) and 51,432
(2018). These counts match the released file exactly, so the gap comes from the
export and nothing was lost in processing; only a re-export from EMIS could
fill it. 78% of Polish firms that report in
both 2015 and 2017 have no 2016 report (12–16% for other years), so the firms
existed and only the 2016 statements are missing. Calendar-year labels keep
these gaps from shifting labels, but Polish distress
events in 2016–2017 are under-represented (45 and 54 events vs 175–204 per year
before and 425–454 after). In those event years the test positives are mostly
Hungarian while negatives remain mostly Polish, which lowers pooled ROC-AUC
(pre-rerun numbers: 0.69 pooled vs about 0.81–0.83 within each country for
`h = 3`, events in 2016). At a fixed event year, performance decreases monotonically with the
horizon; comparing horizons over test years 2013–2015 mixes in these event
years and makes `h = 5` look better than `h = 3–4`.

## Features

Not used as features: identifiers and free text, three degenerate ratios,
`year`, **`operational_status`** and
**`number_of_employees`**. Both are firm-level snapshots from data extraction
time, i.e. look-ahead leakage under a chronological protocol:
`operational_status` changes for only 154 firms and status 0 has a 5.6× higher
positive rate; `number_of_employees` changes for only 4,128 of 203,900 firms and
its band 0 has a 4× higher positive rate. `legal_form` and `state` are also
nearly constant but show no strong link to the label and are kept; the
`*_Sector` features are computed per year.

Every model gets the same matrix, built per split: one-hot `country`,
`sector_1`, `legal_form` and `state` (levels from train); NAICS codes stay
numeric; an `n_missing` column counting the missing raw features of each row;
columns constant or all-missing in the training rows dropped; continuous
columns (more than two distinct training values) clipped at the training 0.5%
and 99.5% percentiles; median imputation and standardization fit on train. In
a logistic-regression check `n_missing` raised PR-AUC by 0.003–0.007 at
`h = 1–2`; per-feature missingness indicators gave similar gains with 22–80
extra columns, so the single count was kept to limit the width for TabPFN and
TabICL. Clipping cut the largest standardized test values from about 3,400 sd
to about 35.

## Time splits

For each horizon `h` and test year `Y` (2013 to `2020 - h`):

- test: all rows from year `Y`;
- pool: every row with outcome year `t + h <= Y`, with its final label;
- validation: the two most recent pool years;
- train: all earlier pool rows (expanding window from 2006).

One model is trained per `(h, Y)`; parameters are fit on training years only,
following Gu, Kelly and Xiu (2020). The pool used to also require
`label_observed_year <= Y`. That counted positives as known in their event
year while excluding distressed survivors of the same year, so the newest
validation year held only failures (e.g. `h = 1`, `Y = 2019`: 540 failures
kept, 1,215 survivors dropped). The pool is now every row with outcome year
`t + h <= Y`, with its final label from the full panel, as for test labels.
Some training and validation negatives are thus confirmed only by filings after
`Y` (at `h = 1`, about 2-8k of ~400k training and 10-33k of ~170k validation
rows per task; firms with reporting gaps). This was judged marginal; in a
logistic-regression check ROC-AUC and PR-AUC stayed within 0.003 of the old
setup and only F1 moved.

Events end in 2020, so horizon `h` is testable up to `2020 - h`, giving 25
cells. The minimum-positives thresholds, skip reasons and the availability
margin were removed; a split with a single class raises an error. Splits are
computed on the fly from the label files, so they cannot go stale. Test years
start in 2013 because the 2012 cells had very small training sets.

## Evaluation

- **Tasks and tracks.** A task is a prediction origin (test year) and a
  horizon. The main track has the 15 tasks whose event year (test year + h) is
  2018–2020: every horizon is scored on the same failures, and the event years
  2016–2017 distorted by the Poland 2016 gap are avoided. The full track has
  all 25 tasks and is used for performance over time and robustness. Runners
  compute all 25 tasks; tracks are applied only when summarizing
  (`evaluate.py`, `time_models.py`), and `cells_main.txt` was removed.
- **Primary metric: country-stratified ROC-AUC**, the probability that a
  distressed firm ranks above a healthy firm from the same country and year,
  pooled over the track's tasks (covariate-adjusted ROC; Janes and Pepe, 2008).
  It never compares scores across separately trained yearly models (Forman and
  Scholz, 2010) or across countries. Where the country mix is stable it equals
  the pooled AUC; where coverage shifts it, it removes the artifact (pre-rerun
  numbers: XGBoost `h = 3`, test years 2013–2015, 0.813 stratified vs 0.728
  pooled). With it, performance decreases monotonically with the horizon in
  every window.
- Secondary: recall at 1% and 0.1% FPR (stratified the same way), PR-AUC per
  task, pooled ROC-AUC per task (for comparison with prior work), and F1,
  precision and recall from counts summed over tasks at the validation
  threshold.
- Uncertainty: firm-clustered bootstrap (firms resampled with all their test
  rows), 95% intervals, and paired differences between models on the same
  resamples. The standard summary has no seen/unseen or per-country subsets;
  they can be derived from the stored scores.
- Score files store validation and test rows (`split` column), so thresholds
  can be recomputed later. `evaluate.py` reads only `h*/Y*/*.parquet`, uses the
  test rows, fails on duplicate rows or conflicting labels, and writes
  `{track}_summary.csv`, `{track}_paired.csv` and `{track}_per_split.csv`.
- **For others:** task membership files keyed by (`emis_id`, `year`), the
  evaluation script, and our per-row baseline predictions, so new methods can be
  compared to the baselines with paired tests without retraining them.

## Baselines and tuning

- Models: logistic regression, XGBoost, LightGBM, CatBoost and **TabM** (via
  `pytabkit`). RealMLP was removed from the config. The sklearn MLP and random
  forest were removed.
- Tuning budget, to state in the paper: logistic regression and the GBDTs get
  40 trials, TabM 20, the foundation models the six-option context grid.
- Compute: logistic regression and the GBDTs fit locally (about 7–8 hours for
  all 25 cells with 40 trials, pre-rerun estimate); TabM and the foundation
  models run on Athena.
- The old fixed grids (100–200 trees, depth and learning rate only) were poorly
  shaped: on a diagnostic split every model preferred the lowest-capacity corner
  and validation PR-AUC peaked after 20–100 trees, i.e. the issue is overfitting
  with few positives, not too few trees.
- New tuning: 40 Optuna (TPE) trials per model and split over
  regularization-focused search spaces (`configs/baselines/standard.yaml`),
  early stopping on the validation years (up to 5,000 trees, patience 200).
  LightGBM runs with `deterministic=True` and `force_row_wise=True`.
- TabM: 20 Optuna trials over the Gorishniy et al. (2025) default space as in
  pytabkit's `TabM_HPO` (`tabm-mini`, k = 32, piecewise-linear embeddings;
  learning rate, weight decay (0 or log-uniform), 1–4 blocks, block width
  64–1024, dropout (0 or uniform), embedding size 8–32, 2–128 bins), batch size
  fixed at 1024.
- Selection metric: **validation PR-AUC**. PR-AUC emphasizes the top of the
  ranking, which is how an early-warning list is used (Saito and Rehmsmeier,
  2015; McDermott et al., 2024, who recommend PR-AUC for this kind of top-heavy
  intervention setting). The decision threshold is then chosen by validation F1.
  Both ROC-AUC and PR-AUC are reported.
- TabM early-stops on validation ROC-AUC: on cross-entropy it stopped within a
  few epochs at the long horizons, where validation positives are few, and fell
  below logistic regression (pre-rerun, default TabM settings: main-track
  stratified ROC-AUC 0.70/0.63 at h=4/5, versus 0.78/0.71 on ROC-AUC).
- All models use a single seed (42), as the earlier MLP baseline did.
- Each (model, horizon, test year) writes its own score and metrics files
  (with timings, hardware and provenance: config hash, hash of the
  `src/v4finbench/data` and `models` code, label-file hash, package versions,
  commit, dirty flag). A cell is skipped only when the config, code and data
  hashes and the versions all match; otherwise it reruns. Jobs can run in
  parallel and be resubmitted.
- Setup is `uv sync --locked --all-extras`; the old `uv sync --extra dev`
  uninstalled torch, tabpfn and tabicl.
- `time_models.py` counts search time as `tuning_train_seconds +
  tuning_val_inference_seconds`.

## Open items

- Re-release the Kaggle dataset from this repository, with the corrected
  country codes.
- Rerun all results under the current protocol: baselines on the Mac mini,
  TabM and the foundation models on Athena. Numbers marked pre-rerun come from
  the old protocol.
- Foundation-model fine-tuning (deferred).
- Update `CITATION.cff` once the ACIIDS title is fixed.
- On macOS, run neural models in a separate process from XGBoost/LightGBM:
  torch and Homebrew's `libomp` clash (not an issue on Linux).

## References

- Gu, Kelly, Xiu (2020). Empirical Asset Pricing via Machine Learning. RFS.
- Forman, Scholz (2010). Apples-to-Apples in Cross-Validation Studies. SIGKDD
  Explorations.
- Janes, Pepe (2008). Adjusting for Covariates in Studies of Diagnostic,
  Screening, or Prognostic Markers: An Old Concept in a New Setting. American
  Journal of Epidemiology.
- Saito, Rehmsmeier (2015). The Precision-Recall Plot Is More Informative than
  the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS
  ONE.
- McDermott et al. (2024). A Closer Look at AUROC and AUPRC under Class
  Imbalance. NeurIPS.
- Gorishniy et al. (2025). TabM: Advancing Tabular Deep Learning with
  Parameter-Efficient Ensembling. ICLR.
