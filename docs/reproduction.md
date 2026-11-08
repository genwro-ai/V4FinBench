# Reproduction

```bash
uv sync --locked --all-extras
```

This installs every extra (dev tools, `pytabkit`, torch, TabPFN, TabICL). A
narrower `uv sync --extra dev` removes the others from the environment.

## Data

Place `company_years.parquet` in `data/raw/` (see the README), then build the
labels, describe the splits and summarize the data:

```bash
uv run python scripts/build_labels.py
uv run python scripts/build_temporal_splits.py
uv run python scripts/summarize_data.py
```

`build_temporal_splits.py` writes `data/temporal_splits/split_definition.json`,
`cells.txt` and `tasks_h{h}.parquet` (task membership by `emis_id` and year);
`summarize_data.py` writes row and positive counts by horizon, country and year
to `results/generated/data_summary/`.

## Baselines

```bash
uv run python scripts/run_baselines.py
```

Runs every model in `configs/baselines/standard.yaml` (logistic regression,
XGBoost, LightGBM, CatBoost, TabM) on all 25 tasks. Useful options:
`--models xgboost catboost`, `--horizons 1 3`, `--test-year 2014`,
`--n-trials 5` for a quick run, `--save-models`.

On macOS, run `tabm` in a separate invocation from `xgboost`/`lightgbm`: torch
and Homebrew's `libomp` cannot share a process.

## Foundation models

TabPFN-3.5 (`tabpfn==9.2.0`) and TabICL v2 (`tabicl==2.2.0`) need a GPU. The
TabPFN-3.5 weights require an accepted license and a Prior Labs API key
(`TABPFN_TOKEN`) on first download; on offline nodes, copy the weight cache and
set `TABPFN_MODEL_CACHE_DIR`.

In-context (no training) runs through the baseline runner with its own config:
`tabpfn_default` and `tabicl_default` use a 100k-row stratified sample of the
training set as context; `tabpfn_tuned` and `tabicl_tuned` pick the context per
task on validation PR-AUC from the grid in the config.

```bash
uv run python scripts/run_baselines.py \
  --config configs/foundation/in_context.yaml --models tabpfn_default
```

Fine-tuning is deferred. It runs one estimator and sampling variant per call
(sampling: `none`, `undersample`). For each task it fine-tunes for up to 10
epochs per learning rate in `configs/foundation/finetune.yaml`, early stopping
on the validation years (patience 3), keeps the learning rate with the best
validation PR-AUC and saves that run's best-epoch weights next to its results.

```bash
uv run python scripts/finetune_foundation.py --estimator tabpfn --sampling none
```

## Athena (Slurm)

Stage the raw data and weights once under `$SCRATCH/V4FinBench-assets`
(`company_years.parquet`, `tabpfn/tabpfn-v3.5-20260909.safetensors`, and the
TabICL checkpoint in a Hugging Face cache under `hf/`). `slurm/athena_env.sh`
points the libraries at them in offline mode. In an interactive GPU allocation,
from the checkout:

```bash
bash slurm/setup.sh
```

This installs the environment (`uv sync --locked --all-extras`), builds labels
and task files and checks that both models load. Then submit one array per
model, one element per task (line of `cells.txt`):

```bash
RUNNER=baseline CONFIG=configs/foundation/in_context.yaml MODEL=tabpfn_default \
  sbatch --array=0-24 slurm/task.sbatch
RUNNER=baseline CONFIG=configs/baselines/standard.yaml MODEL=tabm \
  sbatch --array=0-24 slurm/task.sbatch
RUNNER=finetune ESTIMATOR=tabpfn SAMPLING=none sbatch --array=0-24 slurm/task.sbatch
```

## Outputs and evaluation

`run_baselines.py` writes one pair of files per model and split under
`results/generated/baselines/h{h}/Y{Y}/` (`finetune_foundation.py` under
`results/generated/finetune/`): `{model}.parquet` with per-row validation and
test scores (model, horizon, test year, `split`, row index, `emis_id`, country,
label, score, thresholded prediction, unseen-firm flag) and
`{model}.metrics.json` with the split's metrics, selected hyperparameters,
timings, hardware and provenance (config hash, hash of the
`src/v4finbench/data` and `models` code, label-file hash, package versions,
commit, dirty flag). A cell is skipped only when its config, code and data
hashes and package versions all match; otherwise it reruns. `--overwrite`
forces a rerun. Jobs can run in parallel and be resubmitted.

Summarize with confidence intervals:

```bash
uv run python scripts/evaluate.py
uv run python scripts/evaluate.py --track full
uv run python scripts/evaluate.py \
  --results results/generated/baselines results/generated/finetune
```

`evaluate.py` reads `h*/Y*/*.parquet` under each `--results` root, uses the test
rows and fails on duplicate rows or conflicting labels. It writes to
`results/generated/summary/`: `{track}_summary.csv` (metrics with 95% intervals
per model and horizon), `{track}_paired.csv` (paired model differences) and
`{track}_per_split.csv` (one row per model and task). Models that do not cover
every task of the track are excluded.

`scripts/time_models.py --models xgboost` refits each task's selected
configuration and times training and inference on the current machine; its
search time is the sum of the tuning trials' training and validation-inference
times.
