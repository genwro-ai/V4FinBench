import argparse
import json
from pathlib import Path

import pandas as pd

from v4finbench.data.splits import TRACKS, in_track_rows
from v4finbench.evaluation.summary import complete_models, evaluate_scores, load_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize per-row test scores with firm-clustered bootstrap CIs."
    )
    parser.add_argument(
        "--results", type=Path, nargs="+", default=[Path("results/generated/baselines")]
    )
    parser.add_argument("--out", type=Path, default=Path("results/generated/summary"))
    parser.add_argument("--track", choices=TRACKS, default="main")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores = complete_models(in_track_rows(load_scores(args.results), args.track))
    per_split = pd.DataFrame(
        json.loads(path.read_text(encoding="utf-8"))
        for root in args.results
        for path in sorted(root.glob("h*/Y*/*.metrics.json"))
    )
    per_split = in_track_rows(
        per_split[per_split["model"].isin(scores["model"].unique())], args.track
    )
    summary, paired = evaluate_scores(scores, n_boot=args.n_boot, seed=args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / f"{args.track}_summary.csv", index=False)
    paired.to_csv(args.out / f"{args.track}_paired.csv", index=False)
    per_split.to_csv(args.out / f"{args.track}_per_split.csv", index=False)
    columns = ["model", "horizon", "n_tasks", "roc_auc", "roc_auc_pooled"]
    columns += ["recall_at_fpr_0.01", "pr_auc", "f1"]
    print(summary[columns].round(3).to_string(index=False))
    print(
        f"Wrote {args.track}_summary.csv, _paired.csv and _per_split.csv to {args.out}"
    )


if __name__ == "__main__":
    main()
