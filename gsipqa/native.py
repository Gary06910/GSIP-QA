"""N3-EMA primitive encoding and sample-level pooling."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from plyfile import PlyData
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

INPUT_DIM = 59
GROUPS = (slice(0, 3), slice(3, 4), slice(4, 7), slice(7, 11), slice(11, 59))


def _get_field_names(vertex: Any) -> list[str]:
    return [prop.name for prop in vertex.properties]


def _stack_fields(data: Any, names: Sequence[str]) -> np.ndarray:
    columns = [np.asarray(data[name], dtype=np.float32).reshape(-1, 1) for name in names]
    return np.concatenate(columns, axis=1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _safe_exp(x: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(x, -20.0, 20.0))


def _normalize_quat(q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(np.asarray(q, dtype=np.float32), axis=1, keepdims=True)
    return np.asarray(q, dtype=np.float32) / np.maximum(norm, eps)


def _normalize_xyz(xyz: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    centered = np.asarray(xyz, dtype=np.float32) - np.asarray(xyz, dtype=np.float32).mean(
        axis=0, keepdims=True
    )
    bbox_diag = float(np.linalg.norm(centered.max(axis=0) - centered.min(axis=0)))
    return centered / max(bbox_diag, eps)


def read_3dgs_ply_to_x59(ply_path: Path) -> np.ndarray:
    """Read centers, opacity, scales, rotations and 48 spherical harmonic coefficients."""
    vertex = PlyData.read(str(ply_path))["vertex"]
    if len(vertex.data) == 0:
        raise ValueError(f"PLY has no primitives: {ply_path}")

    field_names = _get_field_names(vertex)
    xyz_names = ["x", "y", "z"]
    scale_names = ["scale_0", "scale_1", "scale_2"]
    rot_names = ["rot_0", "rot_1", "rot_2", "rot_3"]
    dc_names = ["f_dc_0", "f_dc_1", "f_dc_2"]
    rest_names = [f"f_rest_{index}" for index in range(45)]
    required = xyz_names + ["opacity"] + scale_names + rot_names + dc_names + rest_names
    missing = [name for name in required if name not in field_names]
    if missing:
        raise KeyError(
            f"Missing required 3DGS fields in {ply_path}: {missing}. "
            f"Available fields: {field_names}"
        )

    xyz = _normalize_xyz(_stack_fields(vertex.data, xyz_names))
    opacity = _sigmoid(_stack_fields(vertex.data, ["opacity"]))
    scales = _safe_exp(_stack_fields(vertex.data, scale_names))
    quaternion = canonicalize_quaternion(_normalize_quat(_stack_fields(vertex.data, rot_names)))
    sh = np.concatenate(
        [_stack_fields(vertex.data, dc_names), _stack_fields(vertex.data, rest_names)], axis=1
    ).astype(np.float32)
    x59 = np.concatenate([xyz, opacity, scales, quaternion, sh], axis=1).astype(np.float32)

    if x59.shape[1] != INPUT_DIM:
        raise RuntimeError(
            f"Expected {INPUT_DIM} primitive attributes, got {x59.shape[1]} in {ply_path}"
        )
    if not np.isfinite(x59).all():
        bad = np.argwhere(~np.isfinite(x59))[0].tolist()
        raise ValueError(f"Non-finite primitive attribute in {ply_path} at row/column {bad}")
    return x59


class PrimitiveAutoEncoder(nn.Module):
    """Encode each Gaussian into a 64-dimensional latent vector."""

    def __init__(self, in_dim: int = 59, hidden_dim: int = 128, emb_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, emb_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(x)
        return latent, self.decoder(latent)


def canonicalize_quaternion(q):
    """Choose the same sign for equivalent rotations q and -q."""
    first = (np.abs(q) > 1e-8).argmax(axis=1)
    pivot = q[np.arange(len(q)), first]
    return np.where((pivot < -1e-8)[:, None], -q, q)


def sample_primitives(primitives, count, seed):
    if len(primitives) <= count:
        return primitives
    opacity = np.maximum(primitives[:, 3].astype(np.float64), 1e-8)
    indices = np.random.default_rng(seed).choice(
        len(primitives), count, replace=False, p=opacity / opacity.sum()
    )
    return primitives[indices]


def subset_seed(seed, key, draw):
    # This prefix is part of the sampling seed.
    token = f"native-v5|{seed}|{key}|subset-{draw}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little") % (2**31 - 1)


def consistency_loss(model, primitives, mean, std, seed, key, device):
    count = (len(primitives) + 1) // 2
    embeddings = []
    for draw in (0, 1):
        sample = sample_primitives(primitives, count, subset_seed(seed, key, draw))
        z = model.encode(torch.from_numpy((sample - mean) / std).to(device))
        pooled = torch.cat([z.mean(dim=0), z.max(dim=0).values])
        embeddings.append(F.normalize(pooled, dim=-1, eps=1e-8))
    return 1.0 - (embeddings[0] * embeddings[1]).sum()


def train_encoder(samples, params, device):
    """Fit primitive statistics and an EMA autoencoder on the training split."""

    data = np.concatenate(list(samples.values()))
    mean = data.mean(0, keepdims=True)
    std = np.maximum(data.std(0, keepdims=True), 1e-6)
    data = torch.from_numpy((data - mean) / std)
    seed = params["seed"]
    torch.manual_seed(seed)
    model = PrimitiveAutoEncoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    average = {k: v.clone() for k, v in model.state_dict().items()}
    decay = params["ema_decay"]
    order = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(data), batch_size=params["batch_size"], shuffle=True, generator=order
    )
    ids = list(samples)
    for epoch in range(1, params["epochs"] + 1):
        for batch_idx, (batch,) in enumerate(loader):
            batch = batch.to(device)
            _, reconstruction = model(batch)
            errors = F.smooth_l1_loss(
                reconstruction, batch, reduction="none", beta=params["recon_beta"]
            )
            # Equal weights keep the 48 spherical harmonic channels from dominating.
            recon = torch.stack([errors[:, part].mean() for part in GROUPS]).mean()
            sid = ids[batch_idx % len(ids)]
            key = f"epoch={epoch}|batch={batch_idx}|sample={sid}"
            consistency = consistency_loss(model, samples[sid], mean, std, seed, key, device)
            loss = recon + params["consistency_weight"] * consistency
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    average[name].mul_(decay).add_(param, alpha=1 - decay)
    model.load_state_dict(average)
    return model.eval(), mean, std


@torch.inference_mode()
def native_descriptor(primitives, model, mean, std, params, index, device):
    """Return log count followed by the mean and max of the 64 latent coordinates."""
    pooled = []
    for repeat in range(params["draws"]):
        seed = params["seed"] + index + 1009 * repeat
        x = sample_primitives(primitives, params["points"], seed)
        z = model.encode(torch.from_numpy((x - mean) / std).to(device)).cpu().numpy()
        # Pool on the CPU to preserve the feature export's accumulation order.
        pooled.append(np.concatenate([z.mean(0), z.max(0)]))
    return np.concatenate([[np.log1p(len(primitives))], np.mean(pooled, axis=0)]).astype(np.float32)


def build_native(frame, paths, dataset, fold, splits, folder, params, device):
    selection, final = splits
    indices = frame.manifest_index.to_dict()
    columns = ["n_primitives"] + [
        f"primemb_{stat}_{i:03d}" for stat in ("mean", "max") for i in range(64)
    ]
    stages = [
        ("selection", selection, ("inner_train", "inner_val")),
        ("final", final, ("outer_train", "outer_test")),
    ]
    for stage, split, labels in stages:
        out = folder / f"fold_{fold}" / stage
        out.mkdir(parents=True, exist_ok=True)
        samples = {
            sid: sample_primitives(
                read_3dgs_ply_to_x59(paths[sid]), params["points"], params["seed"] + indices[sid]
            )
            for sid in split[0]
        }
        model, mean, std = train_encoder(samples, params, device)
        del samples
        if stage == "final":
            torch.save(
                {
                    "encoder": model.state_dict(),
                    "mean": torch.from_numpy(mean),
                    "std": torch.from_numpy(std),
                    "params": params,
                    "sample_indices": indices,
                    "dataset": dataset,
                    "fold": fold,
                },
                out / "encoder.pt",
            )
        for ids, label in zip(split, labels):
            features = [
                native_descriptor(
                    read_3dgs_ply_to_x59(paths[sid]), model, mean, std, params, indices[sid], device
                )
                for sid in ids
            ]
            pd.DataFrame(features, index=ids, columns=columns).to_csv(
                out / f"native_{label}.csv", index_label="sample_id"
            )
