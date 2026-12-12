"""CLIP ViT-L/14 embeddings in camera order."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

CLIP_MODEL = "openai/clip-vit-large-patch14"


def view_paths(folder: Path, sample_id: str):
    return [folder / f"{sample_id}_{index:02d}.png" for index in range(1, 13)]


def load_clip(source, device):
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(source)
    model = CLIPModel.from_pretrained(source).eval().to(device)
    return processor, model


@torch.inference_mode()
def encode_views(paths, processor, model, device, dataset):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
    if dataset == "3dgsqa":
        features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
    else:
        output = model.get_image_features(pixel_values=pixels)
        features = output if isinstance(output, torch.Tensor) else output.pooler_output
    return F.normalize(features.float(), dim=1).cpu().numpy()


def extract_views(folder, ids, dataset, source, device, out):
    processor, model = load_clip(source, device)
    ordered = sorted(ids)
    paths = [p for sid in ordered for p in view_paths(folder, sid)]
    batch = 12 if dataset == "3dgsqa" else 64
    vectors = [
        encode_views(paths[i : i + batch], processor, model, device, dataset)
        for i in range(0, len(paths), batch)
    ]
    features = np.concatenate(vectors).reshape(len(ordered), 12, 768)
    np.save(out / "clip12_features.npy", features)
    (out / "clip12_sample_ids.txt").write_text("\n".join(ordered) + "\n")
