"""Train GSIP-QA using locally extracted features."""

import argparse
from pathlib import Path

import pandas as pd

from gsipqa.data import metadata, read_splits
from gsipqa.metrics import fold_metrics
from gsipqa.training import train_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["3dgsqa", "mugsqa"])
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--splits", type=Path, required=True, help="Local CSV used for N3-EMA extraction."
    )
    parser.add_argument("--fold", type=int, help="Train only this fold from the CSV.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path("outputs") / args.dataset
    frame = metadata(args.metadata or Path("data") / args.dataset / "metadata.xlsx", args.dataset)
    features = args.features or root / "features"
    output = args.output or root / "models"
    folds = read_splits(args.splits, frame.index, args.fold)
    results = [
        train_fold(frame, args.dataset, fold, splits, features, output, args.device)
        for fold, splits in folds.items()
    ]
    predictions = pd.concat(results, ignore_index=True)
    scores = fold_metrics(predictions)
    print(scores)
    if args.fold is None:
        predictions.to_csv(output / "predictions.csv", index=False)
        scores.to_csv(output / "fold_metrics.csv")
        print(scores.mean())


if __name__ == "__main__":
    main()
