"""Preprocessing for the trimmed SqueezeNet dataset router."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE = 128
FILL_RGB = (114, 114, 114)
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def letterbox(image: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    """Resize an RGB image without changing aspect ratio, then pad to square."""
    image = image.convert("RGB")
    scale = min(size / image.width, size / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), FILL_RGB)
    canvas.paste(image, ((size - width) // 2, (size - height) // 2))
    return canvas


def preprocess_image(image: Image.Image, size: int = INPUT_SIZE) -> np.ndarray:
    """Return normalized float32 NCHW input for PyTorch/ONNX."""
    image = np.asarray(letterbox(image, size), dtype=np.float32) / 255.0
    image = (image - MEAN) / STD
    return np.transpose(image, (2, 0, 1))[None].astype(np.float32, copy=False)


def preprocess_path(path: str | Path, size: int = INPUT_SIZE) -> np.ndarray:
    with Image.open(path) as image:
        return preprocess_image(image, size)
