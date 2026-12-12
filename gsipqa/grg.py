"""Gaussian relational geometry from unnormalized 3D centers."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
from plyfile import PlyData
from sklearn.neighbors import NearestNeighbors

EPS = 1e-8


def _normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n <= eps:
        raise ValueError("vector norm too small")
    return (v / n).astype(np.float64)


def _project_to_tangent(v: np.ndarray, n_hat: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n_hat = _normalize_vec(n_hat)
    return (v - float(np.dot(v, n_hat)) * n_hat).astype(np.float64)


def _angle_between(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    a_hat = _normalize_vec(a, eps=eps)
    b_hat = _normalize_vec(b, eps=eps)
    c = float(np.clip(np.dot(a_hat, b_hat), -1.0, 1.0))
    return float(np.arccos(c))


def _normal_angle_abs(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Use the unsigned angle because PCA normals have arbitrary sign."""
    a_hat = _normalize_vec(a, eps=eps)
    b_hat = _normalize_vec(b, eps=eps)
    c = float(np.clip(abs(np.dot(a_hat, b_hat)), 0.0, 1.0))
    return float(np.arccos(c))


def load_ply_points(ply_path: Path) -> np.ndarray:
    if not ply_path.exists():
        raise FileNotFoundError(ply_path)

    ply = PlyData.read(str(ply_path))
    if "vertex" not in ply:
        raise KeyError(f"No vertex element in {ply_path}")
    vertex = ply["vertex"]
    names = [p.name for p in vertex.properties]
    required = ["x", "y", "z"]
    missing = [k for k in required if k not in names]
    if missing:
        raise KeyError(f"Missing fields {missing} in {ply_path.name}")

    x = np.asarray(vertex.data["x"], dtype=np.float32).reshape(-1, 1)
    y = np.asarray(vertex.data["y"], dtype=np.float32).reshape(-1, 1)
    z = np.asarray(vertex.data["z"], dtype=np.float32).reshape(-1, 1)
    points = np.concatenate([x, y, z], axis=1).astype(np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise RuntimeError(f"Invalid point shape from {ply_path}: {points.shape}")
    if points.shape[0] < 3:
        raise RuntimeError(f"Need at least 3 points in {ply_path}, got {points.shape[0]}")
    return points


def build_neighborhood(points: np.ndarray, k: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    n = pts.shape[0]
    if n < 3:
        raise RuntimeError("Too few points for neighborhood")
    k_eff = int(max(1, min(k, n - 1)))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm="auto")
    nn.fit(pts)
    _, ind = nn.kneighbors(pts, return_distance=True)
    return ind.astype(np.int32)


def neighbors_without_self(indices: np.ndarray) -> list[list[int]]:
    out: list[list[int]] = []
    for i, row in enumerate(np.asarray(indices)):
        nbrs = [int(j) for j in row.tolist() if int(j) != i]
        if len(nbrs) == 0:
            raise RuntimeError(f"Point {i} has no neighbor after removing self-loop")
        out.append(nbrs)
    return out


def estimate_normals(
    points: np.ndarray, adjacency: Sequence[Sequence[int]], eps: float = 1e-8
) -> np.ndarray:
    """Estimate a normal from the least principal axis of each neighborhood."""

    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    normals = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        nbrs = list(adjacency[i])
        if len(nbrs) < 3:
            continue
        X = pts[np.asarray(nbrs, dtype=np.int64)]
        X = X - X.mean(axis=0, keepdims=True)

        cov = (X.T @ X) / max(X.shape[0], 1)
        try:
            eigvals, eigvecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            continue
        normal = eigvecs[:, int(np.argmin(eigvals))]
        nrm = np.linalg.norm(normal)
        if not np.isfinite(nrm) or nrm <= eps:
            continue
        normals[i] = (normal / nrm).astype(np.float32)
    return normals


def relation_token(points, normals, i, j, k, closed):
    """Pack type, direction drift, three log lengths and three unsigned angles."""
    path = (i, j, k, i) if closed else (i, j, k)
    direction = _normalize_vec(_project_to_tangent(points[j] - points[i], normals[i]))
    transported = _normalize_vec(direction)
    for vertex in path:
        transported = _normalize_vec(_project_to_tangent(transported, normals[vertex]))

    token = np.zeros(8, dtype=np.float32)
    token[0] = int(closed)
    token[1] = _angle_between(transported, direction)
    # Chains leave the third edge and angle at zero.
    for slot, (a, b) in enumerate(pairwise(path)):
        token[2 + slot] = np.log(float(np.linalg.norm(points[b] - points[a])) + EPS)
        token[5 + slot] = _normal_angle_abs(normals[a], normals[b])
    return token


def compact_summary(tokens_sel: np.ndarray) -> np.ndarray:
    """Summarize drift, log edge lengths and normal angles for one relation type."""

    if tokens_sel is None or tokens_sel.size == 0:
        return np.zeros((8,), dtype=np.float32)

    x = np.asarray(tokens_sel, dtype=np.float64)
    resid = x[:, 1]

    edge_vals = x[:, 2:5].reshape(-1)
    edge_vals = edge_vals[np.abs(edge_vals) > 1e-12]
    if edge_vals.size == 0:
        edge_vals = x[:, 2:5].reshape(-1)

    angle_vals = x[:, 5:8].reshape(-1)
    angle_vals = angle_vals[np.abs(angle_vals) > 1e-12]
    if angle_vals.size == 0:
        angle_vals = x[:, 5:8].reshape(-1)

    out = np.asarray(
        [
            float(np.nanmean(resid)),
            float(np.nanmedian(resid)),
            float(np.nanmedian(np.abs(resid - np.nanmedian(resid)))),
            np.nanquantile(resid, 0.90),
            float(np.nanmean(edge_vals)),
            float(np.nanmedian(np.abs(edge_vals - np.nanmedian(edge_vals)))),
            float(np.nanmean(angle_vals)),
            float(np.nanmedian(np.abs(angle_vals - np.nanmedian(angle_vals)))),
        ],
        dtype=np.float32,
    )

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def representative_indices(tokens_g: np.ndarray, k: int) -> np.ndarray:
    """Rank tokens by robust distance to the median, breaking ties in path order."""

    n = int(tokens_g.shape[0])
    if n == 0 or k <= 0:
        return np.zeros((0,), dtype=np.int64)

    feat = np.asarray(tokens_g[:, 1:], dtype=np.float64)  # exclude type flag
    med = np.nanmedian(feat, axis=0)
    mad = np.nanmedian(np.abs(feat - med[None, :]), axis=0)
    mad = np.maximum(mad, EPS)
    zfeat = (feat - med[None, :]) / mad[None, :]
    dist = np.sqrt(np.nanmean(zfeat**2, axis=1))

    count = min(int(k), n)
    return np.argsort(dist, kind="stable")[:count].astype(np.int64)


def relation_tokens(points, graph_k=20, anchors=2048):
    """Enumerate ordered two-hop paths. A closure adds the geometric edge back to i."""
    adjacency = neighbors_without_self(build_neighborhood(points, graph_k))
    normals = estimate_normals(points, adjacency)
    indices = np.linspace(0, len(points) - 1, min(anchors, len(points)), dtype=np.int64)
    tokens = []
    for i in indices.tolist():
        for j in adjacency[i][:4]:
            candidates = [k for k in adjacency[j] if k != i][:2]
            for closed in (False, True):
                for k in candidates:
                    try:
                        token = relation_token(points, normals, i, j, k, closed)
                    except ValueError:
                        # Coincident points and invalid normals have no tangent direction.
                        continue
                    tokens.append(token)
    if not tokens:
        raise ValueError("No valid paths for GRG")
    return np.stack(tokens)


def descriptor(tokens, representatives=64):
    blocks = []
    for kind in (0, 1):
        group = tokens[tokens[:, 0] == kind]
        selected = representative_indices(group, representatives)
        blocks.append(compact_summary(group[selected]))
    return np.concatenate(blocks)


def extract_grg(path):
    return descriptor(relation_tokens(load_ply_points(path)))
