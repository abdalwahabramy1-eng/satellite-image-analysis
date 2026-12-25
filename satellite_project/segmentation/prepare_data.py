"""Member 4: pair LoveDA images with masks, check them and resize them once.

    python -m segmentation.prepare_data --raw_dir data/loveda_raw

Expected input (the Zenodo zips extracted into data/loveda_raw/):
    Train/<Urban or Rural>/images_png/*.png   and   Train/<Urban or Rural>/masks_png/*.png
    Val/<Urban or Rural>/images_png/*.png     and   Val/<Urban or Rural>/masks_png/*.png
Extra folder levels (e.g. Train/Train/...) are fine: we search for the 'images_png' folders.

Output (flat, easy to load):  data/loveda_<size>/<Train|Val>/images/*.png and masks/*.png
Images are resized with bilinear interpolation. Masks are resized with NEAREST so that the
class ids (0 = no-data, 1..7 = classes) are never blended into wrong values.
The official Test split has no public masks, so it cannot be used for evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import config
from utils import ensure_dir


def find_pairs(split_dir):
    """List (domain, image_path, mask_path) and check that every image has its mask."""
    pairs = []
    for image_dir in sorted(Path(split_dir).rglob("images_png")):
        mask_dir = image_dir.parent / "masks_png"
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"{mask_dir} not found: this split has no masks (the Test split has none)")
        for image_path in sorted(image_dir.glob("*.png")):
            mask_path = mask_dir / image_path.name
            if not mask_path.exists():
                raise FileNotFoundError(f"No mask for image {image_path}")
            pairs.append((image_dir.parent.name, image_path, mask_path))
    if not pairs:
        raise FileNotFoundError(f"No images_png folders with images found in {split_dir}")
    return pairs


def prepare_split(raw_split_dir, output_split_dir, size, limit=None):
    pairs = find_pairs(raw_split_dir)
    if limit:
        pairs = pairs[:limit]
    image_dir = ensure_dir(Path(output_split_dir) / "images")
    mask_dir = ensure_dir(Path(output_split_dir) / "masks")
    pixel_counts = np.zeros(8, dtype=np.int64)
    seen = set()
    for domain, image_path, mask_path in pairs:
        image = Image.open(image_path).convert("RGB")
        mask = np.array(Image.open(mask_path))
        if mask.ndim != 2:
            raise ValueError(f"{mask_path} is not a single-channel mask (shape {mask.shape})")
        if image.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"Image and mask sizes differ for {image_path.name}")
        if mask.max() > 7:
            raise ValueError(f"{mask_path.name} has class ids above 7: {np.unique(mask)}")
        name = f"{domain}_{image_path.name}"          # Urban and Rural may reuse file names
        if name in seen:
            raise ValueError(f"Two files map to {name} ({image_path}). Remove the duplicated folder.")
        seen.add(name)
        image.resize((size, size), Image.Resampling.BILINEAR).save(image_dir / name)
        small_mask = Image.fromarray(mask.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)
        small_mask.save(mask_dir / name)
        pixel_counts += np.bincount(np.array(small_mask).flatten(), minlength=8)
    return len(pairs), pixel_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default=str(config.LOVEDA_RAW_DIR))
    parser.add_argument("--out_dir", default=None, help="default: data/loveda_<size>")
    parser.add_argument("--size", type=int, default=config.SEG_TILE_SIZE)
    parser.add_argument("--limit", type=int, default=None, help="only prepare N images per split (quick test)")
    arguments = parser.parse_args()

    arguments.out_dir = arguments.out_dir or str(config.DATA_DIR / f"loveda_{arguments.size}")
    info = {"size": arguments.size}
    for split in ("Train", "Val"):
        count, pixels = prepare_split(Path(arguments.raw_dir) / split, Path(arguments.out_dir) / split,
                                      arguments.size, arguments.limit)
        labeled = pixels[1:].sum()
        percentages = {name: round(float(100 * pixels[i + 1] / max(labeled, 1)), 2) for i, name in enumerate(config.SEG_CLASS_NAMES)}
        expected = {"Train": 2522, "Val": 1669}[split]
        if not arguments.limit and count != expected:
            print(f"WARNING: {split} has {count} pairs, the official split has {expected}. "
                  "Check for an incomplete download/extraction or duplicated folders.")
        info[split] = {"images": count, "no_data_pixels_percent": round(float(100 * pixels[0] / pixels.sum()), 2),
                       "class_pixel_percent": percentages}
        print(split, count, "image/mask pairs | class pixel % :", percentages)
    (Path(arguments.out_dir) / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print("Prepared data in", arguments.out_dir)


if __name__ == "__main__":
    main()
