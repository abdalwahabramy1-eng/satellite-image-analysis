"""Member 6: evaluate a trained U-Net on the official LoveDA Val split.

    python -m evaluation.evaluate_segmentation                                  # prepared tiles
    python -m evaluation.evaluate_segmentation --raw_dir data/loveda_raw        # 1024 x 1024 masks

With --raw_dir the scores are computed against the untouched 1024 masks, so models trained on
different tile sizes can be compared fairly. Reports overall, Urban and Rural results."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

import config
from evaluation.metrics import confusion_matrix, segmentation_metrics
from segmentation.dataset import SegmentationDataset, get_eval_transform
from segmentation.model import load_checkpoint
from segmentation.prepare_data import find_pairs
from segmentation.train import backup
from utils import ensure_dir, get_device
from visualization.plots import plot_bars, plot_curves, plot_segmentation_samples


def samples(data_dir, raw_dir, tile_size):
    """Yield (domain, input tensor, label mask as class ids with 255 = ignore)."""
    if raw_dir:
        mean = torch.tensor(config.IMAGE_MEAN).view(3, 1, 1)
        std = torch.tensor(config.IMAGE_STD).view(3, 1, 1)
        for domain, image_path, mask_path in find_pairs(Path(raw_dir) / "Val"):
            image = Image.open(image_path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.BILINEAR)
            tensor = (torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255 - mean) / std
            mask = torch.from_numpy(np.array(Image.open(mask_path))).long() - 1
            yield domain, tensor, torch.where(mask < 0, config.IGNORE_INDEX, mask)
    else:
        dataset = SegmentationDataset(Path(data_dir) / "Val", transform=get_eval_transform())
        for index in range(len(dataset)):
            image, mask = dataset[index]
            if image.shape[-1] != tile_size:
                raise ValueError(f"Checkpoint expects {tile_size}px tiles but {data_dir} holds {image.shape[-1]}px. "
                                 f"Run prepare_data --size {tile_size} or pass --data_dir / --raw_dir.")
            yield dataset.image_paths[index].stem.split("_")[0], image, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(config.UNET_WEIGHTS))
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--raw_dir", default=None)
    parser.add_argument("--out_dir", default=str(config.SEG_RESULTS_DIR))
    parser.add_argument("--samples", type=int, default=6)
    arguments = parser.parse_args()
    device = get_device()
    if not Path(arguments.weights).exists():
        raise FileNotFoundError(f"{arguments.weights} not found. Run: python -m segmentation.train")
    model = load_checkpoint(arguments.weights, device)
    tile_size = model.meta["tile_size"]
    data_dir = arguments.data_dir or config.DATA_DIR / f"loveda_{tile_size}"
    loss_function = nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX, reduction="sum")

    size = (config.SEG_NUM_CLASSES, config.SEG_NUM_CLASSES)
    matrices, total_loss, total_pixels = {}, 0.0, 0
    images, true_masks, predicted_masks, per_domain = [], [], [], {}
    with torch.no_grad():
        for domain, image, mask in samples(data_dir, arguments.raw_dir, tile_size):
            scores = model(image.unsqueeze(0).to(device))
            if scores.shape[-2:] != mask.shape:
                scores = F.interpolate(scores, size=mask.shape, mode="bilinear", align_corners=False)
            target = mask.unsqueeze(0).to(device)
            total_loss += loss_function(scores, target).item()
            total_pixels += int((mask != config.IGNORE_INDEX).sum())
            predicted = scores.argmax(dim=1)[0].cpu()
            matrices.setdefault(domain, torch.zeros(size, dtype=torch.long))
            matrices[domain] += confusion_matrix(predicted, mask, config.SEG_NUM_CLASSES, config.IGNORE_INDEX)
            # a few examples from EVERY domain (the old code only ever showed the first files)
            if per_domain.get(domain, 0) < (arguments.samples + 1) // 2:
                per_domain[domain] = per_domain.get(domain, 0) + 1
                images.append(image); true_masks.append(mask); predicted_masks.append(predicted)

    matrix = sum(matrices.values())
    metrics = segmentation_metrics(matrix)
    loss = total_loss / max(total_pixels, 1)
    metrics.update({"test_loss": loss, "class_names": config.SEG_CLASS_NAMES, "confusion_matrix": matrix.tolist(),
                    "per_domain": {d: segmentation_metrics(m) for d, m in matrices.items()},
                    "protocol": {"labels": "1024 raw masks" if arguments.raw_dir else f"{tile_size} prepared masks",
                                 "input": tile_size, "weights": str(arguments.weights), "checkpoint": model.meta}})

    out = ensure_dir(arguments.out_dir)
    names = ["metrics_unet.json", "curves_unet.png", "per_class_iou_dice.png", "samples_unet.png"]
    for name in names:
        backup(out / name)
    (out / names[0]).write_text(json.dumps(metrics, indent=2))
    history_path = Path(arguments.weights).parent / "history.json"
    if not history_path.exists():
        history_path = config.SEG_RESULTS_DIR / "history_unet.json"
    if history_path.exists():
        plot_curves(json.loads(history_path.read_text()), ("train_loss", "val_loss"), ("val_pixel_acc", "val_miou"),
                    "U-Net", out / names[1])
    plot_bars(config.SEG_CLASS_NAMES, {"IoU": [v or 0 for v in metrics["per_class_iou"]],
                                       "Dice": [v or 0 for v in metrics["per_class_dice"]]},
              "score", "Per-class IoU and Dice (official Val)", out / names[2])
    shown = [F.interpolate(i[None], size=m.shape, mode="bilinear", align_corners=False)[0]
             for i, m in zip(images, true_masks)]
    plot_segmentation_samples(shown, true_masks, predicted_masks, out / names[3])

    print(f"CE {loss:.4f} | pixel accuracy {metrics['pixel_accuracy']:.2%} | mean IoU {metrics['mean_iou']:.4f} "
          f"| mean Dice {metrics['mean_dice']:.4f}")
    for domain, values in metrics["per_domain"].items():
        print(f"  {domain}: mIoU {values['mean_iou']:.4f} | pixel accuracy {values['pixel_accuracy']:.2%}")
    for name, iou in zip(config.SEG_CLASS_NAMES, metrics["per_class_iou"]):
        print(f"  {name:<12} IoU {iou if iou is None else round(iou, 4)}")


if __name__ == "__main__":
    main()
