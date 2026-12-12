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
def encode_views(paths, processor, model, device):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
    features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
    return F.normalize(features.float(), dim=1).cpu().numpy()


def extract_views(folder, ids, source, device, out):
    processor, model = load_clip(source, device)
    ordered = sorted(ids)
    vectors = [encode_views(view_paths(folder, sid), processor, model, device) for sid in ordered]
    np.save(out / "clip12_features.npy", np.stack(vectors))
    (out / "clip12_sample_ids.txt").write_text("\n".join(ordered) + "\n")
