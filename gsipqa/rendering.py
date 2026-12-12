"""Camera and rasterizer inputs shared by the two view generators."""

import math

import numpy as np
import torch
from plyfile import PlyData

NUM_VIEWS = 12


class PipelineParams:
    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False


class MiniCam:
    def __init__(
        self,
        width,
        height,
        fovy,
        fovx,
        znear,
        zfar,
        world_view_transform,
        full_proj_transform,
    ):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        self.camera_center = world_view_transform.inverse()[3, :3]


def detect_sh_degree(ply_path):
    properties = PlyData.read(str(ply_path))["vertex"].properties
    count = sum(p.name.startswith("f_rest_") for p in properties)
    return min(3, int(math.sqrt((count + 3) / 3) - 1))


def projection_matrix(znear, zfar, fov_x, fov_y):
    tan_half_fov_y = math.tan(fov_y / 2)
    tan_half_fov_x = math.tan(fov_x / 2)
    top = tan_half_fov_y * znear
    bottom = -top
    right = tan_half_fov_x * znear
    left = -right
    matrix = torch.zeros(4, 4)
    matrix[0, 0] = 2.0 * znear / (right - left)
    matrix[1, 1] = 2.0 * znear / (top - bottom)
    matrix[0, 2] = (right + left) / (right - left)
    matrix[1, 2] = (top + bottom) / (top - bottom)
    matrix[3, 2] = 1.0
    matrix[2, 2] = zfar / (zfar - znear)
    matrix[2, 3] = -(zfar * znear) / (zfar - znear)
    return matrix


def auto_center_and_scale(gaussians):
    if hasattr(gaussians, "get_bounds"):
        bound_min, bound_max = gaussians.get_bounds()
        if torch.is_tensor(bound_min):
            bound_min = bound_min.detach().cpu().numpy()
        if torch.is_tensor(bound_max):
            bound_max = bound_max.detach().cpu().numpy()
        center = 0.5 * (bound_min + bound_max)
        bbox_size = np.linalg.norm(bound_max - bound_min)
    else:
        xyz = gaussians._xyz.detach().cpu().numpy()
        center = np.mean(xyz, axis=0)
        distances = np.linalg.norm(xyz - center, axis=1)
        bbox_size = np.percentile(distances, 90) * 2.0
    if bbox_size < 1e-4:
        bbox_size = 1.0
    return center.astype(np.float32), float(bbox_size)


def distance_for_coverage(bbox_size, fov_deg, coverage):
    fov_rad = np.radians(fov_deg)
    return (bbox_size / coverage) / (2.0 * np.tan(fov_rad / 2.0))


def load_gaussians(ply_path):
    from scene.gaussian_model import GaussianModel

    gaussians = GaussianModel(sh_degree=detect_sh_degree(ply_path))
    gaussians.load_ply(str(ply_path))
    return gaussians


def render_rgb(cam: MiniCam, gaussians, pipeline: PipelineParams, bg: torch.Tensor) -> np.ndarray:
    from gaussian_renderer import render

    with torch.no_grad():
        pkg = render(cam, gaussians, pipeline, bg, scaling_modifier=1.0)
    image_np = pkg["render"].detach().cpu().permute(1, 2, 0).numpy()
    image_np = np.clip(image_np, 0, 1)
    image_np = (image_np * 255).astype(np.uint8)
    return image_np
