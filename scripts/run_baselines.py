import argparse
from pathlib import Path

import yaml

from v4finbench.data.io import iter_splits
from v4finbench.data.schema import HORIZONS, horizon_file
from v4finbench.evaluation.results import cell_dir, is_current, provenance, save_run
from v4finbench.models.baselines import run_baseline, trial_budget


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the tabular baselines on the walk-forward splits."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/generated/baselines"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/baselines/standard.yaml")
    )
    parser.add_argument(
        "--models", nargs="+", default=None, help="Default: every model in the config."
    )
    parser.add_argument(
        "--horizons", type=int, nargs="+", choices=HORIZONS, default=HORIZONS
    )
    parser.add_argument("--test-year", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    models = args.models or list(config["models"])
    unknown = set(models) - set(config["models"])
    if unknown:
        raise ValueError(f"Models missing from {args.config}: {sorted(unknown)}")

    for df, split in iter_splits(args.data_dir, args.horizons, args.test_year):
        cell = cell_dir(args.out, split.horizon, split.test_year)
        for model_name in models:
            metrics_path = cell / f"{model_name}.metrics.json"
            model_config = config["models"][model_name]
            expected = provenance(
                {
                    "model": model_config,
                    "n_trials": trial_budget(model_config, config, args.n_trials),
                    "early_stopping_rounds": config.get("early_stopping_rounds"),
                    "random_state": args.random_state,
                },
                args.data_dir / horizon_file(split.horizon),
            )
            if is_current(metrics_path, expected) and not args.overwrite:
                print(f"Skipping {metrics_path} (current)", flush=True)
                continue
            result = run_baseline(
                df,
                split,
                model_name,
                config,
                random_state=args.random_state,
                n_trials=args.n_trials,
                output_dir=cell if args.save_models else None,
                progress=not args.no_progress,
            )
            save_run(cell, result, df, expected)
            m = result.metrics
            print(
                f"{model_name:>20s} h{split.horizon} Y{split.test_year}: "
                f"ROC-AUC={m['roc_auc']:.3f} "
                f"PR-AUC={m['pr_auc']:.3f} F1={m['f1']:.3f} "
                f"R@FPR1%={m['recall_at_fpr_0.01']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
