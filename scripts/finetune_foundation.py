import argparse
from pathlib import Path

import yaml

from v4finbench.data.io import iter_splits
from v4finbench.data.schema import HORIZONS, horizon_file
from v4finbench.evaluation.results import cell_dir, is_current, provenance, save_run
from v4finbench.models.foundation.finetune import (
    SAMPLING_NAMES,
    finetuned_model_name,
    run_finetune,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune TabPFN or TabICL on the walk-forward tasks."
    )
    parser.add_argument("--estimator", choices=["tabpfn", "tabicl"], required=True)
    parser.add_argument("--sampling", choices=list(SAMPLING_NAMES), required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/foundation/finetune.yaml")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/generated/finetune"))
    parser.add_argument(
        "--horizons", type=int, nargs="+", choices=HORIZONS, default=HORIZONS
    )
    parser.add_argument("--test-year", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    model_name = finetuned_model_name(args.estimator, args.sampling)

    for df, split in iter_splits(args.data_dir, args.horizons, args.test_year):
        cell = cell_dir(args.out, split.horizon, split.test_year)
        metrics_path = cell / f"{model_name}.metrics.json"
        expected = provenance(
            {
                "config": config,
                "estimator": args.estimator,
                "sampling": args.sampling,
                "random_state": args.random_state,
            },
            args.data_dir / horizon_file(split.horizon),
        )
        if is_current(metrics_path, expected) and not args.overwrite:
            print(f"Skipping {metrics_path} (current)", flush=True)
            continue
        result = run_finetune(
            df,
            split,
            args.estimator,
            args.sampling,
            config,
            output_dir=cell / f"{model_name}_weights",
            random_state=args.random_state,
        )
        save_run(cell, result, df, expected)
        m = result.metrics
        print(
            f"{model_name} h{split.horizon} Y{split.test_year}: "
            f"ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} "
            f"lr={result.details['learning_rate']:g} "
            f"epoch={result.details['best_epoch']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
