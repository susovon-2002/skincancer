"""Deterministic dermoscopic image loading and quality checks."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter


def load_rgb(path: Path, size: int = 224, preserve_aspect: bool = False) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if preserve_aspect:
            im.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (size, size), (0, 0, 0))
            canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
            im = canvas
        else: im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def image_quality(image: np.ndarray) -> dict:
    arr = np.asarray(image, dtype=np.uint8)
    gray = np.dot(arr[..., :3], [0.299, 0.587, 0.114])
    # Gradient variance approximates sharpness; luminance std is a simple contrast measure.
    gy, gx = np.gradient(gray.astype(np.float32))
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blur = float((gx * gx + gy * gy).mean())
    flags = []
    if brightness < 25 or brightness > 230: flags.append("extreme brightness")
    if contrast < 18: flags.append("low contrast")
    if blur < 18: flags.append("possibly blurred")
    return {"brightness": brightness, "contrast": contrast, "sharpness": blur,
            "status": "review" if flags else "acceptable", "flags": flags}


def optional_clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc: raise RuntimeError("OpenCV is required for CLAHE") from exc
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
