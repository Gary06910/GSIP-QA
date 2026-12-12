"""Dataset metadata and user-supplied sample assignments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def normalize_id(x) -> str:
    s = str(x).strip().lower()
    for ext in [".ply", ".png", ".jpg", ".jpeg", ".mp4"]:
        s = s.removesuffix(ext)
    return s


def load_mos_table(mos_path: Path) -> pd.DataFrame:
    df = pd.read_excel(mos_path)
    lower = {c.lower(): c for c in df.columns}

    if "3dgs_name" in lower:
        sid = df[lower["3dgs_name"]].map(normalize_id)
    elif "sample_id" in lower:
        sid = df[lower["sample_id"]].map(normalize_id)
    else:
        raise KeyError(f"Cannot infer sample id column from {list(df.columns)}")

    if "content" in lower:
        content = df[lower["content"]].map(normalize_id)
    elif "content_name" in lower:
        content = df[lower["content_name"]].map(normalize_id)
    else:
        raise KeyError(f"Cannot infer content column from {list(df.columns)}")

    if "mos" not in lower:
        raise KeyError(f"Cannot infer MOS column from {list(df.columns)}")
    mos = df[lower["mos"]].astype(float)

    out = pd.DataFrame({"sample_id": sid, "content": content, "MOS": mos})
    out = out.drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)
    return out


def metadata(path, dataset):
    frame = load_mos_table(path)
    if dataset == "mugsqa":
        frame = frame.sort_values("sample_id").reset_index(drop=True)
    frame["manifest_index"] = np.arange(len(frame))
    return frame.set_index("sample_id")


def read_splits(path, sample_ids, fold=None):
    """Read each fold in CSV row order, including the train/val union for refitting."""
    rows = pd.read_csv(path, dtype={"sample_id": str}, keep_default_na=False)
    if not {"fold", "sample_id", "split"}.issubset(rows.columns):
        raise ValueError("Split CSV requires columns fold,sample_id,split")
    if not pd.api.types.is_integer_dtype(rows["fold"]):
        raise ValueError("Split CSV fold numbers must be integers")
    if fold is not None:
        rows = rows.loc[rows["fold"] == fold]
    if rows.empty:
        raise ValueError("No matching folds in the supplied CSV")
    rows["sample_id"] = rows["sample_id"].map(normalize_id)
    if not rows["sample_id"].isin(sample_ids).all():
        raise ValueError("Split CSV contains samples missing from the metadata")
    if rows.duplicated(["fold", "sample_id"]).any():
        raise ValueError("A sample may appear only once per fold")
    test_ids = rows.loc[rows["split"] == "test", "sample_id"]
    if test_ids.duplicated().any():
        raise ValueError("Test samples must be distinct across folds")

    folds = {}
    for number, group in rows.groupby("fold"):
        role = group["split"]
        if set(role) != {"train", "val", "test"}:
            raise ValueError(f"Fold {number} must contain train, val and test rows")
        for name in ("val", "test"):
            if (role == name).sum() < 2:
                raise ValueError(f"Fold {number} needs at least two {name} samples for PLCC")
        ids = group["sample_id"]
        selection = (ids[role == "train"].tolist(), ids[role == "val"].tolist())
        final = (ids[role != "test"].tolist(), ids[role == "test"].tolist())
        folds[int(number)] = (selection, final)
    return folds


def read_features(path, ids):
    frame = pd.read_csv(
        path, index_col="sample_id", dtype={"sample_id": str}, keep_default_na=False
    )
    # Use sample-major storage so reductions follow the same order as stacked rows.
    return np.ascontiguousarray(frame.loc[ids].to_numpy(dtype=np.float32))


def read_views(folder):
    ids = (folder / "clip12_sample_ids.txt").read_text().splitlines()
    views = np.load(folder / "clip12_features.npy", mmap_mode="r")
    if views.shape != (len(ids), 12, 768) or len(set(ids)) != len(ids):
        raise ValueError("Expected 12 CLIP embeddings for each distinct sample")
    return dict(zip(ids, views))


def ply_paths(raw, frame):
    paths = {normalize_id(p.name): p for p in raw.rglob("*.ply")}
    missing = frame.index.difference(paths)
    if len(missing):
        raise FileNotFoundError(f"Missing PLY for {missing[0]} under {raw}")
    return paths
