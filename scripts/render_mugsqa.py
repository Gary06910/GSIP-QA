"""Render twelve evenly spaced views of each MUGSQA object."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "mugsqa" / "raw"
DEFAULT_MOS_XLSX = PROJECT_ROOT / "data" / "mugsqa" / "metadata.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "mugsqa" / "views"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 12 MUGSQA views used by the CLIP stream."
    )
    parser.add_argument(
        "--renderer-root",
        type=Path,
        default="./gaussian-splatting",
        help="Path to the Gaussian Splatting checkout. Defaults to %(default)s.",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--mos-xlsx", type=Path, default=DEFAULT_MOS_XLSX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--render-width", type=int, default=960)
    parser.add_argument("--render-height", type=int, default=960)
    return parser.parse_args()


def safe_look_at(eye, target, up=None):
    if up is None:
        up = np.asarray([0, 1, 0])
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    side = np.cross(forward, up)
    if np.linalg.norm(side) < 1e-6:
        side = np.asarray([1, 0, 0])
    side = side / np.linalg.norm(side)
    corrected_up = np.cross(side, forward)
    rotation = np.asarray(
        [
            [side[0], side[1], side[2]],
            [corrected_up[0], corrected_up[1], corrected_up[2]],
            [-forward[0], -forward[1], -forward[2]],
        ]
    )
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = rotation
    world_to_camera[:3, 3] = -rotation @ eye
    flip = np.asarray([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    return flip @ world_to_camera


def generate_adaptive_orbit_cameras(gaussians, width, height):
    center, bbox_size = auto_center_and_scale(gaussians)
    orbit_distance = distance_for_coverage(bbox_size, fov_deg=60.0, coverage=0.7)
    fov_y = math.radians(60)
    fov_x = 2 * math.atan(math.tan(fov_y / 2) * width / height)
    cameras = []
    for index in range(NUM_VIEWS):
        angle = 2.0 * np.pi * index / NUM_VIEWS
        eye = np.asarray(
            [
                center[0] + orbit_distance * np.sin(angle),
                center[1] + orbit_distance * np.cos(angle),
                center[2] + orbit_distance * 0.3,
            ]
        )
        view = safe_look_at(eye, center, up=np.asarray([0, 0, 1]))
        world_to_camera = torch.tensor(view, dtype=torch.float32).cuda().transpose(0, 1)
        projection = projection_matrix(0.01, 100.0, fov_x, fov_y).cuda().transpose(0, 1)
        full_projection = world_to_camera.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
        cameras.append(
            MiniCam(
                width,
                height,
                fov_y,
                fov_x,
                0.01,
                100.0,
                world_to_camera,
                full_projection,
            )
        )
    return cameras


def render_sequence(ply_path: Path, output_dir: Path, sample_id: str, args) -> None:
    pipeline = PipelineParams()
    background = torch.ones(3, dtype=torch.float32, device="cuda")
    gaussians = load_gaussians(ply_path)
    cameras = generate_adaptive_orbit_cameras(gaussians, args.render_width, args.render_height)
    for index, camera in enumerate(cameras):
        image = render_rgb(camera, gaussians, pipeline, background)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{sample_id}_{index + 1:02d}.png"), image)
    del gaussians
    torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.renderer_root.expanduser().resolve()))
    raw_root = args.raw_dir.expanduser().resolve()
    mos_xlsx = args.mos_xlsx.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"MUGSQA raw directory not found: {raw_root}")
    if not mos_xlsx.is_file():
        raise FileNotFoundError(f"MUGSQA MOS table not found: {mos_xlsx}")

    metadata = pd.read_excel(mos_xlsx)
    if "3DGS_name" not in metadata.columns:
        raise KeyError("metadata.xlsx must contain column '3DGS_name'")
    sample_ids = sorted(
        metadata["3DGS_name"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.removesuffix(".ply")
        .unique()
        .tolist()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    missing: list[str] = []
    for sample_id in tqdm(sample_ids, desc="Rendering MUGSQA", ncols=100):
        ply_path = raw_root / sample_id / f"{sample_id}.ply"
        if not ply_path.is_file():
            missing.append(sample_id)
            continue
        render_sequence(ply_path, output_dir, sample_id, args)
        completed += 1

    print(f"Rendered: {completed}/{len(sample_ids)} samples")
    print(f"Missing PLY files: {len(missing)}")
    if missing:
        print("First missing sample IDs: " + ", ".join(missing[:10]))


if __name__ == "__main__":
    main()
