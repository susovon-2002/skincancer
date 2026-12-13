"""Local, non-diagnostic image inspection and experimental lesion descriptors."""
from __future__ import annotations

from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_image(data: bytes) -> tuple[np.ndarray, dict]:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose a non-empty image no larger than 10 MB.")
    try:
        with Image.open(BytesIO(data)) as source:
            fmt = (source.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ValueError("Use a JPEG, PNG, or WebP image.")
            width, height = source.size
            if width < 32 or height < 32:
                raise ValueError("Image is too small; choose an image at least 32 × 32 pixels.")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the 40 megapixel safety limit.")
            orientation = source.getexif().get(274, 1)
            image = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.asarray(image, dtype=np.uint8)
            metadata = {"width": int(width), "height": int(height), "format": fmt,
                        "aspect_ratio": float(width / height), "orientation": int(orientation),
                        "bytes": len(data), "pixels": int(width * height)}
            return rgb, metadata
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The image is corrupted or cannot be safely decoded.") from exc


def _entropy(histogram: np.ndarray) -> float:
    p = histogram.astype(float)
    p = p[p > 0] / max(float(p.sum()), 1.0)
    return float(-(p * np.log2(p)).sum())


def image_quality_metrics(rgb: np.ndarray) -> dict:
    """Report measurable image properties; thresholds below are heuristic."""
    import cv2

    image = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gray_entropy = _entropy(np.bincount(gray.ravel(), minlength=256))
    brightness = float(gray.mean())
    saturation = float(hsv[..., 1].mean() / 255)
    edges = cv2.Canny(gray, 80, 160)
    # A black-hat response highlights narrow dark structures; it can also select
    # vignetting, rulers, or naturally dark lesion structures.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    hair_fraction = float((blackhat > 38).mean())
    metrics = {
        "width": int(image.shape[1]), "height": int(image.shape[0]),
        "pixels": int(image.shape[0] * image.shape[1]),
        "aspect_ratio": float(image.shape[1] / image.shape[0]),
        "mean_brightness_0_255": brightness,
        "contrast_std_0_255": float(gray.std()),
        "laplacian_variance_blur_indicator": lap_var,
        "grayscale_entropy_bits": gray_entropy,
        "mean_saturation_0_1": saturation,
        "overexposed_pixel_percent": float((gray >= 250).mean() * 100),
        "underexposed_pixel_percent": float((gray <= 5).mean() * 100),
        "edge_density_percent": float((edges > 0).mean() * 100),
        "estimated_dark_thin_artifact_percent": hair_fraction * 100,
        "rgb_mean": [float(x) for x in image.mean(axis=(0, 1))],
        "rgb_std": [float(x) for x in image.std(axis=(0, 1))],
        "brightness_histogram": np.histogram(gray, bins=32, range=(0, 256))[0].tolist(),
        "hue_histogram": np.histogram(hsv[..., 0], bins=24, range=(0, 180))[0].tolist(),
        "thresholds_are_heuristic": True,
    }
    flags = []
    if brightness < 25 or brightness > 230: flags.append("extreme brightness")
    if metrics["contrast_std_0_255"] < 18: flags.append("low contrast")
    if lap_var < 18: flags.append("possibly blurred")
    metrics["technical_flags"] = flags
    metrics["technical_status"] = "review" if flags else "no simple warning"
    metrics["scope_note"] = "Technical properties do not establish image suitability or diagnosis."
    return metrics


def segment_lesion(rgb: np.ndarray, method: str = "Otsu", use_grabcut: bool = False,
                   morphology: str = "Open + close", iterations: int = 2,
                   threshold_offset: int = 0) -> dict:
    """Create an experimental mask and descriptors, or return an explicit failure."""
    import cv2
    image = np.asarray(rgb, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    work = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale)))) if scale < 1 else image.copy()
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "Adaptive":
        raw = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 31, 5)
    elif method == "K-means color":
        small = cv2.resize(work, (min(work.shape[1], 160), min(work.shape[0], 160)))
        pixels = small.reshape(-1, 3).astype(np.float32)
        cv2.setRNGSeed(42)
        _, labels, centers = cv2.kmeans(pixels, 3, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0), 1, cv2.KMEANS_PP_CENTERS)
        label_map = cv2.resize(labels.reshape(small.shape[:2]).astype(np.uint8), (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
        border = np.concatenate([work[0], work[-1], work[:, 0], work[:, -1]], axis=0).astype(np.float32)
        background = np.median(border, axis=0)
        foreground_idx = int(np.argmax(np.linalg.norm(centers - background[None, :], axis=1)))
        raw = np.where(label_map == foreground_idx, 255, 0).astype(np.uint8)
    elif method == "Watershed":
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        sure_bg = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=2)
        distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(distance, 0.28 * float(distance.max()), 255, 0)
        sure_fg = np.uint8(sure_fg); unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg); markers = markers + 1; markers[unknown > 0] = 0
        markers = cv2.watershed(cv2.cvtColor(work, cv2.COLOR_RGB2BGR), markers.astype(np.int32))
        raw = np.where(markers > 1, 255, 0).astype(np.uint8)
    else:
        _, raw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if threshold_offset:
            raw = np.where(blurred <= np.clip(int(_ + threshold_offset), 0, 255), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    iterations = int(np.clip(iterations, 0, 5))
    mask = raw.copy()
    if morphology in {"Open", "Open + close"} and iterations:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    if morphology in {"Close", "Open + close"} and iterations:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    if use_grabcut:
        rect = (max(1, work.shape[1] // 12), max(1, work.shape[0] // 12),
                max(2, work.shape[1] * 5 // 6), max(2, work.shape[0] * 5 // 6))
        gc_mask = np.zeros(work.shape[:2], np.uint8)
        bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(work, gc_mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            return {"ok": False, "reason": "GrabCut could not initialize a stable foreground mask."}
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours)
    if not contours:
        return {"ok": False, "reason": "No stable contour was found with this experimental method."}
    center = np.array([work.shape[1] / 2, work.shape[0] / 2])
    contours.sort(key=lambda c: (cv2.contourArea(c), -np.linalg.norm(np.mean(c.reshape(-1, 2), axis=0) - center)), reverse=True)
    contour = contours[0]
    area = float(cv2.contourArea(contour)); total = float(work.shape[0] * work.shape[1])
    fraction = area / max(total, 1)
    if fraction < 0.015 or fraction > 0.82:
        return {"ok": False, "reason": f"Largest component covers {fraction:.1%} of the image; mask is too small or broad for descriptors.",
                "mask": mask, "contour": contour, "area_fraction": fraction}
    perimeter = float(cv2.arcLength(contour, True)); hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull)); x, y, bw, bh = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    centroid = [float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])] if moments["m00"] else [float(x + bw/2), float(y + bh/2)]
    circularity = float(4 * math.pi * area / max(perimeter * perimeter, 1e-9))
    hull_solidity = float(area / max(hull_area, 1e-9))
    points = contour.reshape(-1, 2).astype(float)
    cov = np.cov(points.T) if len(points) > 2 else np.eye(2)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    eccentricity = float(math.sqrt(max(0.0, 1 - eig[0] / max(eig[1], 1e-9))))
    major_axis = minor_axis = orientation = None
    if len(contour) >= 5:
        _, axes, angle = cv2.fitEllipse(contour)
        major_axis, minor_axis = sorted((float(axes[0] / scale), float(axes[1] / scale)), reverse=True)
        orientation = float(angle)
    overlay = work.copy(); cv2.drawContours(overlay, [contour], -1, (0, 220, 180), 3)
    cv2.drawContours(overlay, [hull], -1, (255, 190, 0), 2)
    small_gray = cv2.resize(cv2.cvtColor(work, cv2.COLOR_RGB2GRAY), (128, 128))
    descriptors = {
        "segmented_area_pixels": area / (scale * scale), "perimeter_pixels": perimeter / scale,
        "equivalent_diameter_pixels": float(math.sqrt(4 * area / math.pi) / scale),
        "major_axis_length_pixels": major_axis, "minor_axis_length_pixels": minor_axis,
        "orientation_degrees": orientation,
        "bounding_box_pixels": [int(round(v / scale)) for v in (x, y, bw, bh)],
        "centroid_pixels": [float(v / scale) for v in centroid],
        "bounding_box_aspect_ratio": float(bw / max(bh, 1)), "circularity": circularity,
        "compactness_perimeter_squared_over_area": float(perimeter * perimeter / max(area, 1)),
        "solidity": hull_solidity, "eccentricity": eccentricity,
        "extent": float(area / max(bw * bh, 1)),
        "convexity_hull_perimeter_ratio": float(cv2.arcLength(hull, True) / max(perimeter, 1e-9)),
        "contour_irregularity": float(perimeter / max(math.sqrt(4 * math.pi * area), 1e-9)),
        "convex_hull_area_pixels": hull_area / (scale * scale),
        "mask_area_fraction": fraction,
    }
    try:
        from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
        quantized = (small_gray // 16).astype(np.uint8)
        glcm = graycomatrix(quantized, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                            levels=16, symmetric=True, normed=True)
        descriptors.update({f"glcm_{name}": float(graycoprops(glcm, name).mean())
                            for name in ("contrast", "homogeneity", "energy")})
        lbp = local_binary_pattern(small_gray, 8, 1, method="uniform")
        descriptors["lbp_uniform_histogram"] = np.histogram(lbp, bins=np.arange(0, 12))[0].astype(float).tolist()
    except (ImportError, ValueError):
        descriptors["texture_status"] = "scikit-image texture tools unavailable"
    return {"ok": True, "method": "GrabCut" if use_grabcut else method, "morphology": morphology, "mask": mask,
            "contour": contour, "hull": hull, "overlay": overlay,
            "mask_full": cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if scale < 1 else mask,
            "overlay_full": cv2.resize(overlay, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1 else overlay,
            "descriptors": descriptors,
            "note": "Experimental segmentation and image descriptors; not a verified lesion boundary or clinical measurement."}


def dermoscopy_transform(rgb: np.ndarray, *, brightness: float = 0.0, contrast: float = 1.0,
                         gamma: float = 1.0, view: str = "Original", clahe: bool = False,
                         sharpen: float = 0.0, remove_hair: bool = False,
                         histogram_equalization: bool = False) -> np.ndarray:
    """Return a display-only transform; never route it into production inference implicitly."""
    import cv2
    image = np.asarray(rgb, dtype=np.uint8).copy()
    if remove_hair:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        hair = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, mask = cv2.threshold(hair, 10, 255, cv2.THRESH_BINARY)
        image = cv2.inpaint(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), mask, 3, cv2.INPAINT_TELEA)[:, :, ::-1]
    if clahe:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB); light, a, b = cv2.split(lab)
        light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
        image = cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2RGB)
    elif histogram_equalization:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB); light, a, b = cv2.split(lab)
        light = cv2.equalizeHist(light)
        image = cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2RGB)
    image = np.clip((image.astype(np.float32) - 127.5) * float(contrast) + 127.5 + float(brightness), 0, 255)
    image = np.uint8(image)
    gamma = float(np.clip(gamma, 0.2, 3.0))
    if abs(gamma - 1.0) > 1e-6:
        lut = np.clip(((np.arange(256) / 255.0) ** (1 / gamma)) * 255, 0, 255).astype(np.uint8)
        image = cv2.LUT(image, lut)
    if sharpen > 0:
        blur = cv2.GaussianBlur(image, (0, 0), 2.0)
        image = cv2.addWeighted(image, 1 + float(sharpen), blur, -float(sharpen), 0)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV); lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    views = {"Original": image, "Grayscale": cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
             "Red channel": image[:, :, 0], "Green channel": image[:, :, 1], "Blue channel": image[:, :, 2],
             "HSV hue": hsv[:, :, 0], "HSV saturation": hsv[:, :, 1], "HSV value": hsv[:, :, 2],
             "LAB lightness": lab[:, :, 0], "LAB a": lab[:, :, 1], "LAB b": lab[:, :, 2],
             "Color inverted": 255 - image}
    return views.get(view, image)


def color_texture_features(rgb: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Color/texture summaries plus small visualization arrays for a local research UI."""
    import cv2
    from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
    image = np.asarray(rgb, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(1.0, 384 / max(h, w))
    work = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale)))) if scale < 1 else image.copy()
    roi_scope = "whole image" if mask is None else "experimental segmentation mask"
    roi = np.ones(work.shape[:2], np.uint8) if mask is None else cv2.resize(
        (np.asarray(mask) > 0).astype(np.uint8), (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
    if int(roi.sum()) < 16:
        raise ValueError("At least 16 selected pixels are required for color and texture descriptors.")
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV); lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
    def histograms(array, ranges):
        return [cv2.calcHist([array], [channel], roi, [16], ranges[channel]).ravel().astype(int).tolist() for channel in range(3)]
    rgb_hist = histograms(work, [(0, 256)] * 3)
    hsv_hist = histograms(hsv, [(0, 180), (0, 256), (0, 256)])
    lab_hist = histograms(lab, [(0, 256)] * 3)
    values = work[roi > 0].astype(np.float32)
    if len(values) > 5000: values = values[np.linspace(0, len(values)-1, 5000, dtype=int)]
    cv2.setRNGSeed(42); compact = np.ascontiguousarray(values)
    _, labels, centers = cv2.kmeans(compact, min(4, len(compact)), None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    fractions = np.bincount(labels.ravel(), minlength=len(centers)).astype(float); fractions /= max(fractions.sum(), 1)
    palette = sorted([{"rgb": [int(round(v)) for v in centers[i]], "fraction": float(fractions[i])}
                      for i in range(len(centers))], key=lambda x: -x["fraction"])
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY); gray_small = cv2.resize(gray, (128, 128)); quant = (gray_small // 16).astype(np.uint8)
    glcm = graycomatrix(quant, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=16, symmetric=True, normed=True)
    texture = {f"glcm_{name}": float(graycoprops(glcm, name).mean())
               for name in ("contrast", "correlation", "homogeneity", "energy", "dissimilarity")}
    lbp = local_binary_pattern(gray_small, 8, 1, method="uniform")
    flat=work.reshape(-1,3).astype(np.float32)
    label_map=np.argmin(((flat[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1).reshape(work.shape[:2])
    color_map=np.uint8(np.clip(centers[label_map],0,255))
    _, hog_image = hog(gray_small, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1), visualize=True)
    sobel = cv2.magnitude(cv2.Sobel(gray_small, cv2.CV_32F, 1, 0), cv2.Sobel(gray_small, cv2.CV_32F, 0, 1))
    edges = cv2.Canny(gray_small, 80, 160); lap = cv2.Laplacian(gray_small, cv2.CV_32F)
    exterior = work[roi == 0]
    return {"rgb_histograms": rgb_hist, "hsv_histograms": hsv_hist, "lab_histograms": lab_hist,
            "rgb_mean": values.mean(axis=0).tolist(), "rgb_std": values.std(axis=0).tolist(),
            "dominant_palette": palette, "color_entropy": _entropy(np.rint(fractions * 10000).astype(int)),
            "region_scope": roi_scope,
            "color_cluster_map": color_map,
            "lesion_background_mean_rgb_distance": float(np.linalg.norm(values.mean(axis=0)-exterior.mean(axis=0))) if len(exterior) else None,
            "texture": texture,
            "lbp_histogram": np.histogram(lbp, bins=np.arange(0, 12), density=True)[0].astype(float).tolist(),
            "shannon_entropy_gray": _entropy(np.bincount(gray_small.ravel(), minlength=256)),
            "hog_visualization": np.uint8(np.clip(hog_image / max(float(hog_image.max()), 1e-9) * 255, 0, 255)),
            "sobel_visualization": np.uint8(np.clip(sobel / max(float(sobel.max()), 1e-9) * 255, 0, 255)),
            "canny_visualization": edges, "laplacian_visualization": lap,
            "scope_note": "Mathematical image descriptors only; not confirmed dermoscopic structures or disease evidence."}


def abcde_descriptors(rgb: np.ndarray, segmentation: dict) -> dict:
    """Return experimental ABCDE image descriptors without a risk score."""
    import cv2
    if not segmentation.get("ok"):
        return {"ok": False, "reason": segmentation.get("reason", "Segmentation unavailable.")}
    image = np.asarray(rgb, dtype=np.uint8)
    mask = segmentation["mask_full"]
    h, w = mask.shape
    midx, midy = w // 2, h // 2
    left = mask[:, :midx]; right = cv2.flip(mask[:, midx + (w % 2):], 1)
    minw = min(left.shape[1], right.shape[1]); left = left[:, :minw]; right = right[:, :minw]
    top = mask[:midy, :]; bottom = cv2.flip(mask[midy + (h % 2):, :], 0)
    minh = min(top.shape[0], bottom.shape[0]); top = top[:minh]; bottom = bottom[:minh]
    asym_x = float(np.logical_xor(left > 0, right > 0).sum() / max(np.logical_or(left > 0, right > 0).sum(), 1))
    asym_y = float(np.logical_xor(top > 0, bottom > 0).sum() / max(np.logical_or(top > 0, bottom > 0).sum(), 1))
    points = np.column_stack(np.where(mask > 0))
    if len(points):
        lesion_pixels = image[mask > 0].astype(float)
        color_std = [float(v) for v in lesion_pixels.std(axis=0)]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        ys, xs = np.where(mask > 0)
        diameter = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    else:
        color_std = [0.0, 0.0, 0.0]; diameter = 0.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv_mean = [float(v) for v in hsv[mask > 0].mean(axis=0)] if (mask > 0).any() else [0, 0, 0]
    clusters=[]
    if (mask > 0).any():
        pixels=image[mask>0].reshape(-1,3).astype(np.float32)
        if len(pixels)>5000: pixels=pixels[np.linspace(0,len(pixels)-1,5000,dtype=int)]
        if len(pixels)>=3:
            cv2.setRNGSeed(42)
            _,labels,centers=cv2.kmeans(pixels,3,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,20,1.0),1,cv2.KMEANS_PP_CENTERS)
            populations=np.bincount(labels.ravel(),minlength=3)/len(labels)
            clusters=[{"rgb":[int(round(v)) for v in centers[i]],"pixel_fraction":float(populations[i])} for i in range(3)]
    return {
        "A_asymmetry_horizontal_0_1": asym_x,
        "A_asymmetry_vertical_0_1": asym_y,
        "B_border_irregularity": segmentation["descriptors"]["contour_irregularity"],
        "B_compactness": segmentation["descriptors"]["compactness_perimeter_squared_over_area"],
        "C_rgb_within_mask_std": color_std,
        "C_hsv_mean_within_mask": hsv_mean,
        "C_dominant_rgb_clusters": clusters,
        "D_maximum_diameter_pixels": diameter,
        "D_physical_scale": "Unavailable without an image calibration scale; no millimeter estimate made.",
        "E_evolution": "Requires at least two dated images of the same lesion; not inferred from this image.",
        "risk_score": None,
        "note": "Educational image descriptors only. No cancer-risk score or diagnosis is produced.",
    }
