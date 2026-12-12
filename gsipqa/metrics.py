"""Quality metrics computed on raw predictions."""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def metrics(y_pred: np.ndarray, y_true: np.ndarray):
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    srcc = float(spearmanr(y_pred, y_true).correlation)
    plcc = float(pearsonr(y_pred, y_true)[0])
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    krcc = float(kendalltau(y_pred, y_true).correlation)
    srcc = 0.0 if np.isnan(srcc) else srcc
    plcc = 0.0 if np.isnan(plcc) else plcc
    krcc = 0.0 if np.isnan(krcc) else krcc
    return {"PLCC": plcc, "SRCC": srcc, "KRCC": krcc, "RMSE": rmse}


def fold_metrics(predictions):
    if predictions.sample_id.duplicated().any():
        raise ValueError("A sample occurs in more than one test row")
    rows = []
    for fold, group in predictions.groupby("fold"):
        rows.append(dict(fold=fold, **metrics(group.y_pred, group.y_true)))
    return pd.DataFrame(rows).set_index("fold")
