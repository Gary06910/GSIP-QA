"""Score a Gaussian PLY file and its twelve ordered views."""

import argparse
from pathlib import Path

import numpy as np
import torch

from gsipqa.data import normalize_id
from gsipqa.grg import extract_grg
from gsipqa.model import GSIPQA
from gsipqa.native import PrimitiveAutoEncoder, native_descriptor, read_3dgs_ply_to_x59
from gsipqa.normalization import apply_stats
from gsipqa.views import CLIP_MODEL, encode_views, load_clip, view_paths


@torch.inference_mode()
def predict(ply, views, folder, encoder_path, clip_source, device, index=None):
    checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    native = torch.load(encoder_path, map_location="cpu", weights_only=True)
    if native["dataset"] != "3dgsqa" or checkpoint["dataset"] != "3dgsqa":
        raise ValueError("Use a 3DGS-QA encoder and regressor")
    if native["fold"] != checkpoint["fold"]:
        raise ValueError("Use the encoder and regressor from the same fold")
    model = GSIPQA(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    encoder = PrimitiveAutoEncoder()
    encoder.load_state_dict(native["encoder"])
    encoder.eval().to(device)

    sample_id = normalize_id(ply.name)
    if index is None:
        index = native.get("sample_indices", {}).get(sample_id, 0)
    processor, vision = load_clip(clip_source, device)
    image = encode_views(view_paths(views, sample_id), processor, vision, device)
    attributes = native_descriptor(
        read_3dgs_ply_to_x59(ply),
        encoder,
        native["mean"].numpy(),
        native["std"].numpy(),
        native["params"],
        index,
        device,
    )
    grg = extract_grg(ply)
    with np.load(folder / "final_normalizers.npz") as stats:
        streams = [
            torch.from_numpy(apply_stats(x, stats, name)[None]).to(device)
            for x, name in [(image, "clip"), (attributes, "native"), (grg, "grg")]
        ]
    return model(*streams).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Fold directory containing checkpoint.pt and final_normalizers.npz",
    )
    parser.add_argument(
        "--encoder", type=Path, required=True, help="N3-EMA encoder.pt for the same fold"
    )
    parser.add_argument("--clip-model", default=CLIP_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--index",
        type=int,
        help="Override the saved sampling index. Unseen samples default to 0.",
    )
    args = parser.parse_args()
    print(
        predict(
            args.ply, args.views, args.model, args.encoder, args.clip_model, args.device, args.index
        )
    )


if __name__ == "__main__":
    main()
