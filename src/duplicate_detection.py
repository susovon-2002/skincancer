"""Exact and lightweight perceptual duplicate helpers."""
from __future__ import annotations
from pathlib import Path
import hashlib
from PIL import Image, ImageOps


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""): digest.update(chunk)
    return digest.hexdigest()


def difference_hash(path: Path, hash_size: int = 8) -> int:
    """Compatibility alias for the stronger DCT perceptual hash implementation."""
    return perceptual_hash(path, hash_size)


def perceptual_hash(path: Path, hash_size: int = 8) -> int:
    """Return a 64-bit low-frequency DCT hash for near-duplicate candidate search."""
    import numpy as np
    from scipy.fft import dctn
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(im, dtype=np.float32)
    low = dctn(pixels, norm="ortho")[:hash_size, :hash_size]
    flat = low.ravel()
    median = np.median(flat[1:])
    value = 0
    for bit in flat > median:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()
