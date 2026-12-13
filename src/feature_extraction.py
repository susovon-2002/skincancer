"""Disk-cacheable handcrafted image descriptors for classical ML."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image


def extract_features(path: Path, size: int = 128) -> np.ndarray:
    try:
        from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
        from skimage.color import rgb2gray, rgb2hsv
        from skimage.measure import shannon_entropy
    except ImportError as exc: raise RuntimeError("scikit-image is required for handcrafted features") from exc
    rgb = np.asarray(Image.open(path).convert("RGB").resize((size, size)), dtype=np.uint8)
    gray = rgb2gray(rgb)
    hsv = rgb2hsv(rgb)
    feats = [hog(gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True),
             np.histogram(local_binary_pattern((gray * 255).astype(np.uint8), 8, 1, method="uniform"), bins=10, range=(0, 10), density=True)[0]]
    quant = (gray * 15).astype(np.uint8)
    glcm = graycomatrix(quant, [1, 3], [0, np.pi / 4, np.pi / 2], levels=16, symmetric=True, normed=True)
    feats.append(np.array([graycoprops(glcm, p).ravel() for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")]).ravel())
    for channel in (rgb[..., 0], rgb[..., 1], rgb[..., 2], hsv[..., 0], hsv[..., 1], hsv[..., 2]):
        feats.append(np.histogram(channel, bins=16, range=(0, 256) if channel.dtype == np.uint8 else (0, 1), density=True)[0])
    feats.append(np.concatenate([rgb.reshape(-1, 3).mean(0), rgb.reshape(-1, 3).std(0), [shannon_entropy(gray)]]))
    return np.concatenate(feats).astype(np.float32)
