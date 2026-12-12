"""Select an epoch on the inner split, then refit on all outer training samples."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import read_features, read_views
from .metrics import metrics
from .model import GSIPQA
from .normalization import standardize


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rank_loss(scores, mos, limit):
    """Use random pairs within the batch and skip ties."""
    n = len(mos)
    if n < 2:
        return scores.new_zeros(())
    pairs = min(limit, max(256, n * 8))
    i = torch.randint(0, n, (pairs,), device=scores.device)
    j = torch.randint(0, n, (pairs,), device=scores.device)
    valid = (mos[i] - mos[j]).abs() > 1e-8
    if not valid.any():
        return scores.new_zeros(())
    i, j = i[valid], j[valid]
    return F.softplus(-(mos[i] - mos[j]).sign() * (scores[i] - scores[j])).mean()


def make_dataset(arrays, mos):
    return TensorDataset(*(torch.from_numpy(x) for x in (*arrays, mos)))


@torch.no_grad()
def predict_batches(model, loader, device):
    model.eval()
    return torch.cat(
        [model(*(x.to(device) for x in features)).cpu() for *features, _ in loader]
    ).numpy()


def fit(train, valid, config, device, epochs):
    params = config["training"]
    seed = params["seed"]
    seed_all(seed)
    model = GSIPQA(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    # Batch order, initialization and dropout/ranking use independent random streams.
    order = torch.Generator().manual_seed(seed + 10000)
    loader = DataLoader(train, batch_size=params["batch_size"], shuffle=True, generator=order)
    seed_all(seed + 20000)
    best_score, best_epoch = -float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        for *features, target in loader:
            target = target.to(device)
            score = model(*(x.to(device) for x in features))
            loss = F.mse_loss(score, target) + params["rank_loss_weight"] * rank_loss(
                score, target, params["rank_pairs"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
            optimizer.step()

        if valid is None:
            continue
        pred = predict_batches(model, valid, device)
        values = metrics(pred, valid.dataset.tensors[-1].numpy())
        score = 0.7 * values["SRCC"] + (1 - 0.7) * values["PLCC"]
        if score > best_score + 1e-6:
            best_score, best_epoch = score, epoch
        elif epoch - best_epoch >= params["selection_patience"]:
            break
    return model, best_epoch


def train_fold(frame, dataset, fold, splits, features, destination, device):
    config_path = Path(__file__).resolve().parents[1] / "configs" / f"{dataset}.json"
    config = json.loads(config_path.read_text())
    params = config["training"]
    views = read_views(features)
    native = features / "n3_ema" / f"fold_{fold}"
    grg = features / "grg" / "grg_descriptor_grouped_chain_closure_16d.csv"

    def arrays(ids, table):
        return [
            np.stack([views[s] for s in ids]),
            read_features(native / table, ids),
            read_features(grg, ids),
        ]

    def stage(split, train_file, eval_file):
        train_ids, eval_ids = split
        train, other, stats = standardize(
            arrays(train_ids, train_file), arrays(eval_ids, eval_file)
        )
        train_ds = make_dataset(train, frame.loc[train_ids, "MOS"].to_numpy(np.float32))
        eval_ds = make_dataset(other, frame.loc[eval_ids, "MOS"].to_numpy(np.float32))
        return train_ds, DataLoader(eval_ds, batch_size=params["batch_size_eval"]), stats

    selection, final = splits
    train, valid, _ = stage(
        selection, "selection/native_inner_train.csv", "selection/native_inner_val.csv"
    )
    _, selected = fit(train, valid, config, device, params["selection_epochs"])
    epochs = params["final_train_epochs"] or selected
    train, test, stats = stage(final, "final/native_outer_train.csv", "final/native_outer_test.csv")
    model, _ = fit(train, None, config, device, epochs)
    prediction = predict_batches(model, test, device)
    out = destination / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": config["model"],
            "dataset": dataset,
            "fold": fold,
            "selected_epoch": selected,
            "epochs": epochs,
        },
        out / "checkpoint.pt",
    )
    np.savez(out / "final_normalizers.npz", **stats)
    result = pd.DataFrame(
        {
            "fold": fold,
            "sample_id": final[1],
            "content_id": frame.loc[final[1], "content"].tolist(),
            "y_true": test.dataset.tensors[-1].numpy().astype(float),
            "y_pred": prediction.astype(float),
        }
    )
    result.to_csv(out / "predictions.csv", index=False)
    print(f"Fold {fold} selected epoch {selected}, refit for {epochs} epochs", flush=True)
    return result
