"""Per-stream statistics fitted on the current training partition."""

import numpy as np


def robust_standardize_fit(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if x.ndim != 2:
        raise ValueError("Expected 2D array.")
    med = np.median(x, axis=0)
    q1 = np.percentile(x, 25, axis=0)
    q3 = np.percentile(x, 75, axis=0)
    iqr = q3 - q1
    iqr[iqr < 1e-6] = 1.0
    x_r = (x - med) / iqr
    mean = np.mean(x_r, axis=0)
    std = np.std(x_r, axis=0)
    std[std < 1e-6] = 1.0
    x_s = (x_r - mean) / std
    return (
        x_s.astype(np.float32),
        med.astype(np.float32),
        iqr.astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def robust_standardize_apply(
    x: np.ndarray, med: np.ndarray, iqr: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    x_r = (x - med) / iqr
    x_s = (x_r - mean) / std
    return x_s.astype(np.float32)


def standardize(train, other):
    """Pool the view and sample axes when fitting CLIP statistics."""
    train_out, other_out, stats = [], [], {}
    for name, x, y in zip(("clip", "native", "grg"), train, other):
        z, *params = robust_standardize_fit(x.reshape(-1, x.shape[-1]))
        train_out.append(z.reshape(x.shape))
        other_out.append(robust_standardize_apply(y, *params))
        for key, value in zip(("median", "iqr", "mean", "std"), params):
            stats[f"{name}_{key}"] = value
    return train_out, other_out, stats


def apply_stats(x, stats, name):
    return robust_standardize_apply(
        x, *(stats[f"{name}_{k}"] for k in ("median", "iqr", "mean", "std"))
    )
