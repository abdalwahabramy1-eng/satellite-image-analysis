"""NumPy helpers that turn a class-id mask into pictures (used by the GUI and the evaluation)."""
import numpy as np

import config


def colorize_mask(mask):
    """Class ids (H, W) -> RGB image (H, W, 3). Ignored / unknown pixels are black."""
    mask = np.asarray(mask)
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in enumerate(config.SEG_COLORS):
        colored[mask == class_id] = color
    return colored


def overlay_mask(image, mask, alpha=0.5):
    """Blend the colored mask on top of an RGB uint8 image of the same height and width."""
    colored = colorize_mask(mask).astype(np.float32)
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * colored
    return blended.clip(0, 255).astype(np.uint8)


def pixel_distribution(mask):
    """Number and percentage of pixels of every class, as a list of dictionaries."""
    mask = np.asarray(mask)
    total = mask.size
    rows = []
    for class_id, name in enumerate(config.SEG_CLASS_NAMES):
        pixels = int((mask == class_id).sum())
        rows.append({"class": name, "pixels": pixels, "percent": round(100 * pixels / total, 2)})
    return rows
