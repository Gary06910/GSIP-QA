"""Select and render views for each group of aligned 3DGS-QA samples."""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from tqdm import tqdm

from gsipqa.rendering import (
    NUM_VIEWS,
    MiniCam,
    PipelineParams,
    auto_center_and_scale,
    distance_for_coverage,
    load_gaussians,
    projection_matrix,
    render_rgb,
)


@dataclass
class CandidateView:
    azimuth_deg: float
    elev_deg: float
    eye: list[float]
    target: list[float]
    up: list[float]

    score_total: float = -1e18


def normalize_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < eps:
        return v.copy()
    return v / n


def angular_distance_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def safe_look_at(eye, target, up=None):
    if up is None:
        up = np.array([0, 1, 0], dtype=np.float32)
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    f = target - eye
    fn = np.linalg.norm(f)
    if fn < 1e-8:
        raise ValueError("eye and target are too close")
    f = f / fn

    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        s = np.cross(f, alt)
    s = normalize_vec(s)

    u = np.cross(s, f)
    u = normalize_vec(u)

    R_gl = np.array(
        [
            [s[0], s[1], s[2]],
            [u[0], u[1], u[2]],
            [-f[0], -f[1], -f[2]],
        ],
        dtype=np.float64,
    )

    t_gl = -R_gl @ eye
    w2c_gl = np.eye(4, dtype=np.float64)
    w2c_gl[:3, :3] = R_gl
    w2c_gl[:3, 3] = t_gl

    flip_matrix = np.array(
        [
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )

    return flip_matrix @ w2c_gl


def camera_for_view(
    view: CandidateView,
    width: int,
    height: int,
    fov_deg: float = 60.0,
    znear: float = 0.01,
    zfar: float = 100.0,
) -> MiniCam:
    fovY = math.radians(fov_deg)
    fovX = 2.0 * math.atan(math.tan(fovY / 2.0) * width / height)

    view_matrix = safe_look_at(view.eye, view.target, up=view.up)
    w2c = torch.tensor(view_matrix, dtype=torch.float32, device="cuda").transpose(0, 1)
    proj = projection_matrix(znear, zfar, fovX, fovY).cuda().transpose(0, 1)
    full_proj = w2c.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)

    return MiniCam(width, height, fovY, fovX, znear, zfar, w2c, full_proj)


def get_xyz_numpy(gaussians) -> np.ndarray:
    return gaussians._xyz.detach().cpu().numpy().astype(np.float32)


def orthonormal_basis_from_up(up_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    up_axis = normalize_vec(up_axis.astype(np.float64))

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(np.dot(ref, up_axis)) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    u = np.cross(ref, up_axis)
    u = normalize_vec(u)
    v = np.cross(up_axis, u)
    v = normalize_vec(v)

    return u.astype(np.float32), v.astype(np.float32), up_axis.astype(np.float32)


def convex_hull_area_2d(points_2d: np.ndarray) -> float:
    if len(points_2d) < 3:
        return 0.0
    pts = points_2d.astype(np.float32)
    hull = cv2.convexHull(pts)
    return float(cv2.contourArea(hull))


def estimate_upright_axis(xyz: np.ndarray, center: np.ndarray, beta: float = 0.5) -> np.ndarray:
    X = xyz - center[None, :]
    C = np.cov(X.T)
    eigvals, eigvecs = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    axes = []
    for i in range(3):
        e = eigvecs[:, i]
        axes.append(e)
        axes.append(-e)

    best_axis = axes[0]
    best_score = -1e18

    for a in axes:
        a = normalize_vec(a)
        z = np.einsum("ij,j->i", X, a)

        q_low = np.quantile(z, 0.10)
        q_high = np.quantile(z, 0.90)

        base_pts = X[z <= q_low]
        top_pts = X[z >= q_high]

        u, v, _ = orthonormal_basis_from_up(a)

        if len(base_pts) < 8 or len(top_pts) < 8:
            continue

        base_uv = np.stack([base_pts @ u, base_pts @ v], axis=1)
        top_uv = np.stack([top_pts @ u, top_pts @ v], axis=1)

        area_base = convex_hull_area_2d(base_uv)
        area_top = convex_hull_area_2d(top_uv)

        score = area_base - beta * area_top
        if score > best_score:
            best_score = score
            best_axis = a

    return normalize_vec(best_axis).astype(np.float32)


def extract_foreground_mask(rgb: np.ndarray, bg_threshold: int = 8) -> np.ndarray:
    diff = np.abs(rgb.astype(np.int16) - 255).sum(axis=2)
    return (diff > bg_threshold).astype(np.uint8)


def analyze_view_quality(mask: np.ndarray) -> dict[str, float]:
    H, W = mask.shape
    area = float(mask.sum())
    fg_ratio = area / float(H * W)

    if area < 4:
        return {
            "fg_ratio": 0.0,
            "border_ratio": 1.0,
            "bbox_center_offset": 1.0,
            "perimeter_compactness": 0.0,
        }

    ys, xs = np.where(mask > 0)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    bbox_cx = 0.5 * (x0 + x1)
    bbox_cy = 0.5 * (y0 + y1)
    img_cx = 0.5 * (W - 1)
    img_cy = 0.5 * (H - 1)
    bbox_center_offset = math.sqrt((bbox_cx - img_cx) ** 2 + (bbox_cy - img_cy) ** 2) / math.sqrt(
        H * H + W * W
    )

    border_pixels = mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum()
    border_ratio = float(border_pixels) / float(area + 1e-6)

    contours, _ = cv2.findContours(
        (mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    peri = 0.0
    for c in contours:
        peri += cv2.arcLength(c, True)
    perimeter_compactness = (peri * peri) / (area + 1e-6)

    return {
        "fg_ratio": float(fg_ratio),
        "border_ratio": float(border_ratio),
        "bbox_center_offset": float(bbox_center_offset),
        "perimeter_compactness": float(perimeter_compactness),
    }


def score_composition(stats: dict[str, float], target_fg_ratio: float = 0.52) -> float:
    fg_ratio = stats["fg_ratio"]
    border_ratio = stats["border_ratio"]
    center_offset = stats["bbox_center_offset"]
    shape = stats["perimeter_compactness"]

    s_cov = -abs(fg_ratio - target_fg_ratio)
    s_center = -center_offset
    s_shape = math.log(shape + 1.0) / 10.0
    s_clip = -border_ratio

    total = 0.4 * s_cov + 0.2 * s_center + 0.2 * s_shape + 0.2 * s_clip
    return total


def edge_map_gray(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return mag.astype(np.float32)


def score_distortion_sensitivity(
    ref_rgb: np.ndarray,
    probe_rgb: np.ndarray,
    ref_mask: np.ndarray,
    probe_mask: np.ndarray,
) -> float:
    """Measure foreground color, edge and silhouette changes."""

    union_mask = np.logical_or(ref_mask > 0, probe_mask > 0)

    if union_mask.sum() < 4:
        return 0.0

    ref_rgb_f = ref_rgb.astype(np.float32) / 255.0
    probe_rgb_f = probe_rgb.astype(np.float32) / 255.0

    l1_map = np.abs(ref_rgb_f - probe_rgb_f).mean(axis=2)
    l1_val = float(l1_map[union_mask].mean())

    ref_edge = edge_map_gray(ref_rgb) / 255.0
    probe_edge = edge_map_gray(probe_rgb) / 255.0
    edge_diff = np.abs(ref_edge - probe_edge)
    edge_val = float(edge_diff[union_mask].mean())

    mask_diff = np.logical_xor(ref_mask > 0, probe_mask > 0).astype(np.float32)
    mask_val = float(mask_diff.mean())

    total = 0.55 * l1_val + 0.35 * edge_val + 0.10 * mask_val
    return float(total)


def generate_candidate_views(
    center: np.ndarray,
    bbox_size: float,
    basis_u: np.ndarray,
    basis_v: np.ndarray,
    basis_up: np.ndarray,
    azimuth_step_deg: float = 15.0,
    elev_list_deg: tuple[float, ...] = (15.0, 30.0, 45.0),
    coverage: float = 0.75,
) -> list[CandidateView]:
    radius = distance_for_coverage(bbox_size, fov_deg=60.0, coverage=coverage)

    candidates: list[CandidateView] = []
    azimuths = np.arange(0.0, 360.0, azimuth_step_deg, dtype=np.float32)

    for elev_deg in elev_list_deg:
        elev = math.radians(float(elev_deg))
        for az_deg in azimuths:
            az = math.radians(float(az_deg))
            dir_vec = (
                math.cos(elev) * math.cos(az) * basis_u
                + math.cos(elev) * math.sin(az) * basis_v
                + math.sin(elev) * basis_up
            )
            dir_vec = normalize_vec(dir_vec)
            eye = center + radius * dir_vec

            candidates.append(
                CandidateView(
                    azimuth_deg=float(az_deg),
                    elev_deg=float(elev_deg),
                    eye=eye.astype(np.float32).tolist(),
                    target=center.astype(np.float32).tolist(),
                    up=basis_up.astype(np.float32).tolist(),
                )
            )

    return candidates


def score_candidate_views(
    candidates: list[CandidateView],
    ref_gaussians,
    probe_gaussians,
    preview_w: int,
    preview_h: int,
    bg: torch.Tensor,
    dist_weight: float = 0.45,
) -> list[CandidateView]:
    pipeline = PipelineParams()

    composition_list = []
    dist_list = []

    for cand in candidates:
        cam = camera_for_view(cand, preview_w, preview_h)
        ref_rgb = render_rgb(cam, ref_gaussians, pipeline, bg)
        probe_rgb = render_rgb(cam, probe_gaussians, pipeline, bg)

        ref_mask = extract_foreground_mask(ref_rgb)
        probe_mask = extract_foreground_mask(probe_rgb)

        composition_list.append(score_composition(analyze_view_quality(ref_mask)))
        dist_list.append(score_distortion_sensitivity(ref_rgb, probe_rgb, ref_mask, probe_mask))

    composition_arr = np.asarray(composition_list, dtype=np.float64)
    dist_arr = np.asarray(dist_list, dtype=np.float64)

    def norm01(x: np.ndarray) -> np.ndarray:
        mn = float(np.min(x))
        mx = float(np.max(x))
        if mx - mn < 1e-12:
            return np.zeros_like(x)
        return (x - mn) / (mx - mn)

    composition_n = norm01(composition_arr)
    dist_n = norm01(dist_arr)

    for i, cand in enumerate(candidates):
        cand.score_total = float((1.0 - dist_weight) * composition_n[i] + dist_weight * dist_n[i])

    return candidates


def select_balanced_views(
    candidates: list[CandidateView],
    layer_quota: dict[float, int],
    diversity_gamma: float = 0.01,
) -> list[CandidateView]:
    selected: list[CandidateView] = []
    by_layer: dict[float, list[CandidateView]] = {}

    for c in candidates:
        by_layer.setdefault(c.elev_deg, []).append(c)

    for elev_deg, quota in layer_quota.items():
        layer = sorted(by_layer.get(elev_deg, []), key=lambda x: x.score_total, reverse=True)
        if not layer or quota <= 0:
            continue

        chosen_layer: list[CandidateView] = []
        while len(chosen_layer) < min(quota, len(layer)):
            best = None
            best_score = -1e18

            for cand in layer:
                if cand in chosen_layer:
                    continue

                if len(chosen_layer) == 0:
                    score = cand.score_total
                else:
                    min_ang = min(
                        angular_distance_deg(cand.azimuth_deg, c.azimuth_deg) for c in chosen_layer
                    )
                    score = cand.score_total + diversity_gamma * min_ang

                if score > best_score:
                    best_score = score
                    best = cand

            if best is None:
                break
            chosen_layer.append(best)

        selected.extend(chosen_layer)

    return selected


def normalize_stem(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename))[0].strip()


def build_groups(sample_ids):
    groups = {}
    for sid in sample_ids:
        groups.setdefault(sid.split("_", 1)[0], []).append(sid)
    return groups


def choose_reference_sample(
    sample_ids: list[str], prefer_keywords: tuple[str, ...] = ("30k", "25", "ref")
) -> str:
    for kw in prefer_keywords:
        hits = [sid for sid in sample_ids if kw.lower() in sid.lower()]
        if hits:
            return min(hits)
    return min(sample_ids)


def choose_probe_sample(sample_ids: list[str], ref_sid: str) -> str:
    """Use a second reconstruction to score how visible the distortions are."""

    others = [sid for sid in sample_ids if sid != ref_sid]
    if not others:
        return ref_sid
    return max(others)


def select_views_for_reference(
    ref_ply_path: str,
    probe_ply_path: str,
    preview_w: int,
    preview_h: int,
    bg: torch.Tensor,
    dist_weight: float = 0.45,
) -> list[CandidateView]:
    """Select the cameras once and reuse their world coordinates for the entire group."""
    ref_gaussians = load_gaussians(ref_ply_path)
    probe_gaussians = load_gaussians(probe_ply_path)

    center, bbox_size = auto_center_and_scale(ref_gaussians)
    xyz = get_xyz_numpy(ref_gaussians)

    ref_up = estimate_upright_axis(xyz, center)
    ref_u, ref_v, ref_up = orthonormal_basis_from_up(ref_up)

    candidates = generate_candidate_views(
        center=center,
        bbox_size=bbox_size,
        basis_u=ref_u,
        basis_v=ref_v,
        basis_up=ref_up,
        azimuth_step_deg=15.0,
        elev_list_deg=(15.0, 30.0, 45.0),
        coverage=0.75,
    )

    candidates = score_candidate_views(
        candidates=candidates,
        ref_gaussians=ref_gaussians,
        probe_gaussians=probe_gaussians,
        preview_w=preview_w,
        preview_h=preview_h,
        bg=bg,
        dist_weight=dist_weight,
    )

    layer_quota = {15.0: 6, 30.0: 4, 45.0: 2}
    selected = select_balanced_views(
        candidates=candidates,
        layer_quota=layer_quota,
        diversity_gamma=0.01,
    )

    if len(selected) < NUM_VIEWS:
        remaining = [
            c
            for c in sorted(candidates, key=lambda x: x.score_total, reverse=True)
            if c not in selected
        ]
        selected.extend(remaining[: NUM_VIEWS - len(selected)])

    del ref_gaussians
    del probe_gaussians
    torch.cuda.empty_cache()
    return selected[:NUM_VIEWS]


def render_sample(
    ply_path: str,
    output_dir: str,
    model_name: str,
    selected_views: list[CandidateView],
    render_w: int,
    render_h: int,
    bg: torch.Tensor,
):
    pipeline = PipelineParams()
    gaussians = load_gaussians(ply_path)

    os.makedirs(output_dir, exist_ok=True)

    for idx, cand in enumerate(selected_views):
        cam = camera_for_view(cand, render_w, render_h)
        rgb = render_rgb(cam, gaussians, pipeline, bg)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        filename = f"{model_name.lower()}_{idx + 1:02d}.png"
        save_path = os.path.join(output_dir, filename)
        cv2.imwrite(save_path, bgr)

    del gaussians
    torch.cuda.empty_cache()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--renderer-root",
        default="./gaussian-splatting",
        help="Path to the Gaussian Splatting checkout. Defaults to %(default)s.",
    )
    parser.add_argument("--raw-dir", type=str, default="data/3dgsqa/raw")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/3dgsqa/views",
    )
    parser.add_argument("--render-w", type=int, default=960)
    parser.add_argument("--render-h", type=int, default=960)
    parser.add_argument("--preview-w", type=int, default=256)
    parser.add_argument("--preview-h", type=int, default=256)

    parser.add_argument(
        "--ref-keywords",
        type=str,
        default="30k,25,ref",
        help="Comma-separated keywords for reference selection.",
    )

    parser.add_argument(
        "--dist-weight",
        type=float,
        default=0.45,
        help="Distortion sensitivity weight for view selection.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.renderer_root)))
    input_dir = args.raw_dir
    output_dir = args.output_dir

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input_dir not found: {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(".ply")])
    if not files:
        raise RuntimeError(f"No .ply files found in: {input_dir}")

    id_to_file = {normalize_stem(f): os.path.join(input_dir, f) for f in files}

    group_to_samples = build_groups(id_to_file)
    ref_keywords = tuple([x.strip() for x in args.ref_keywords.split(",") if x.strip()])
    bg = torch.ones(3, dtype=torch.float32, device="cuda")

    for group in tqdm(sorted(group_to_samples), desc="Groups"):
        group_sample_ids = group_to_samples[group]
        ref_sid = choose_reference_sample(group_sample_ids, prefer_keywords=ref_keywords)
        probe_sid = choose_probe_sample(group_sample_ids, ref_sid=ref_sid)

        ref_ply_path = id_to_file[ref_sid]
        probe_ply_path = id_to_file[probe_sid]

        selected_views = select_views_for_reference(
            ref_ply_path=ref_ply_path,
            probe_ply_path=probe_ply_path,
            preview_w=args.preview_w,
            preview_h=args.preview_h,
            bg=bg,
            dist_weight=args.dist_weight,
        )

        for sid in group_sample_ids:
            ply_path = id_to_file[sid]
            render_sample(
                ply_path=ply_path,
                output_dir=output_dir,
                model_name=sid,
                selected_views=selected_views,
                render_w=args.render_w,
                render_h=args.render_h,
                bg=bg,
            )


if __name__ == "__main__":
    main()
