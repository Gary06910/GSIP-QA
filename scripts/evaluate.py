"""Report per-fold quality metrics and their arithmetic mean."""

import argparse
from pathlib import Path

import pandas as pd

from gsipqa.metrics import fold_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    values = fold_metrics(pd.read_csv(args.predictions))
    print(values)
    if len(values) > 1:
        print(pd.DataFrame({"mean": values.mean(), "std": values.std(ddof=1)}))


if __name__ == "__main__":
    main()
