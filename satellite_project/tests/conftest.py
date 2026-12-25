"""Synthetic data used by the tests. It only checks that the code works (shapes, pairing,
mask handling, file formats). It says NOTHING about real accuracy."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


@pytest.fixture
def fake_eurosat(tmp_path):
    rng = np.random.default_rng(0)
    for class_index, name in enumerate(config.EUROSAT_CLASSES):
        folder = tmp_path / "eurosat" / name
        folder.mkdir(parents=True)
        for i in range(12):
            pixels = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            pixels[..., class_index % 3] //= 2
            Image.fromarray(pixels).save(folder / f"{name}_{i}.jpg")
    return tmp_path / "eurosat"


@pytest.fixture
def fake_loveda_raw(tmp_path):
    """Mimics the Zenodo layout with 64x64 'tiles'. Mask values 0..7 (0 = no-data)."""
    rng = np.random.default_rng(1)
    for split, count in (("Train", 10), ("Val", 6)):
        for domain in ("Urban", "Rural"):
            image_dir = tmp_path / "raw" / split / split / domain / "images_png"
            mask_dir = image_dir.parent / "masks_png"
            image_dir.mkdir(parents=True); mask_dir.mkdir(parents=True)
            for i in range(count):
                mask = rng.integers(0, 8, (64, 64), dtype=np.uint8)
                image = np.stack([mask * 30] * 3, axis=-1).astype(np.uint8)
                Image.fromarray(image).save(image_dir / f"{i}.png")
                Image.fromarray(mask).save(mask_dir / f"{i}.png")
    return tmp_path / "raw"


@pytest.fixture
def prepared_loveda(fake_loveda_raw, tmp_path):
    from segmentation.prepare_data import prepare_split
    out = tmp_path / "prepared"
    for split in ("Train", "Val"):
        prepare_split(fake_loveda_raw / split, out / split, size=32)
    return out
