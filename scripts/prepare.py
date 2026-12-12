"""Build the three feature streams from Gaussian PLY files and rendered views."""

import argparse
import json
from pathlib import Path

import pandas as pd

from gsipqa.data import metadata, ply_paths, read_splits
from gsipqa.grg import extract_grg
from gsipqa.native import build_native
from gsipqa.views import CLIP_MODEL, extract_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["3dgsqa", "mugsqa"])
    parser.add_argument("--stage", choices=["clip", "grg", "native", "all"], default="all")
    parser.add_argument("--splits", type=Path, help="Local CSV with fold, sample_id and split.")
    parser.add_argument("--fold", type=int, help="Limit N3-EMA extraction to one fold.")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--views", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--clip-model", default=CLIP_MODEL)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    needs_native = args.stage in ("all", "native")
    if needs_native and args.splits is None:
        parser.error("--splits is required for N3-EMA extraction")

    data = Path("data") / args.dataset
    out = Path("outputs") / args.dataset
    folder = args.features or out / "features"
    frame = metadata(args.metadata or data / "metadata.xlsx", args.dataset)
    folds = read_splits(args.splits, frame.index, args.fold) if needs_native else {}
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "clip"):
        extract_views(
            args.views or out / "views",
            frame.index,
            args.dataset,
            args.clip_model,
            args.device,
            folder,
        )
    if args.stage == "clip":
        return
    paths = ply_paths(args.raw or data / "raw", frame)
    if args.stage in ("all", "grg"):
        grg = folder / "grg"
        grg.mkdir(exist_ok=True)
        columns = [
            f"{kind}_{stat}"
            for kind in ("chain", "closure")
            for stat in (
                "drift_mean",
                "drift_median",
                "drift_mad",
                "drift_q90",
                "edge_mean",
                "edge_mad",
                "angle_mean",
                "angle_mad",
            )
        ]
        descriptors = [extract_grg(paths[sid]) for sid in frame.index]
        pd.DataFrame(descriptors, index=frame.index, columns=columns).to_csv(
            grg / "grg_descriptor_grouped_chain_closure_16d.csv"
        )
    if folds:
        config = Path(__file__).resolve().parents[1] / "configs" / "native.json"
        params = json.loads(config.read_text())
        for fold, splits in folds.items():
            print(f"Training N3-EMA for fold {fold}", flush=True)
            build_native(
                frame, paths, args.dataset, fold, splits, folder / "n3_ema", params, args.device
            )


if __name__ == "__main__":
    main()
