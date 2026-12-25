"""Why is validation so much better than the official Val score? Run this on your OLD checkpoint:

    python -m segmentation.prepare_data --size 256
    python -m evaluation.diagnose --weights weights/unet.pt --data_dir data/loveda_256

It changes no weights. Output: results/segmentation/diagnosis.json
 1. Exact duplicate images between the splits.
 2. Class distribution and mean colour of old-train, old-val and official Val, per domain.
 3. mIoU of the checkpoint on the old random validation split and on official Val, per domain.
 4. Official Val again after re-estimating BatchNorm statistics on unlabeled Val images
    (a diagnostic only; do not report it as the model's score)."""
import argparse
import copy
import hashlib
import json

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import config
from evaluation.metrics import confusion_matrix, segmentation_metrics
from segmentation.dataset import SegmentationDataset, get_eval_transform, split_indices
from segmentation.model import load_checkpoint
from utils import ensure_dir, get_device


def domain_indices(dataset, indices):
    groups = {}
    for i in indices:
        groups.setdefault(dataset.image_paths[i].stem.split("_")[0], []).append(i)
    return groups


def measure(model, dataset, indices, device):
    size = config.SEG_NUM_CLASSES
    matrix = torch.zeros(size, size, dtype=torch.long)
    pixels, colour, count = torch.zeros(size), torch.zeros(3), 0
    with torch.no_grad():
        for images, masks in DataLoader(Subset(dataset, indices), batch_size=4):
            predicted = model(images.to(device)).argmax(dim=1).cpu()
            matrix += confusion_matrix(predicted, masks, size, config.IGNORE_INDEX)
            pixels += torch.bincount(masks[masks != config.IGNORE_INDEX], minlength=size)
            colour += images.mean(dim=(2, 3)).sum(dim=0)
            count += len(images)
    colour = colour / count * torch.tensor(config.IMAGE_STD) + torch.tensor(config.IMAGE_MEAN)
    metrics = segmentation_metrics(matrix)
    return {"tiles": count, "miou": metrics["mean_iou"], "pixel_accuracy": metrics["pixel_accuracy"],
            "per_class_iou": metrics["per_class_iou"],
            "class_percent": [round(float(v), 2) for v in 100 * pixels / pixels.sum().clamp(min=1)],
            "mean_rgb": [round(float(v), 3) for v in colour]}


def adapt_batchnorm(model, dataset, device):
    model = copy.deepcopy(model)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None
    model.train()
    with torch.no_grad():
        for images, _ in DataLoader(dataset, batch_size=8, shuffle=True):
            model(images.to(device))
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(config.UNET_WEIGHTS))
    parser.add_argument("--data_dir", default=str(config.DATA_DIR / "loveda_256"))
    arguments = parser.parse_args()
    device = get_device()
    torch.manual_seed(config.SEED)
    model = load_checkpoint(arguments.weights, device)
    train = SegmentationDataset(f"{arguments.data_dir}/Train", transform=get_eval_transform())
    official = SegmentationDataset(f"{arguments.data_dir}/Val", transform=get_eval_transform())
    old_train, old_validation = split_indices(train.image_paths, "random")

    digest = lambda path: hashlib.md5(path.read_bytes()).hexdigest()
    train_hashes = [digest(p) for p in train.image_paths]
    in_train = {train_hashes[i] for i in old_train}
    report = {"class_names": config.SEG_CLASS_NAMES, "duplicates": {
        "old_val_in_old_train": sum(train_hashes[i] in in_train for i in old_validation),
        "official_val_in_train": sum(digest(p) in set(train_hashes) for p in official.image_paths)}}

    sets = {"old_train": (train, old_train), "old_val": (train, old_validation),
            "official_val": (official, list(range(len(official))))}
    for name, (dataset, indices) in sets.items():
        report[name] = {"all": measure(model, dataset, indices, device)}
        for domain, subset in domain_indices(dataset, indices).items():
            report[name][domain] = measure(model, dataset, subset, device)
        for domain, values in report[name].items():
            print(f"{name:13s} {domain:6s} tiles {values['tiles']:5d}  mIoU {values['miou']:.4f}  rgb {values['mean_rgb']}")
    adapted = adapt_batchnorm(model, official, device)
    report["official_val_adapted_batchnorm"] = measure(adapted, official, list(range(len(official))), device)
    print("duplicates", report["duplicates"])
    print(f"official Val with re-estimated BatchNorm: mIoU {report['official_val_adapted_batchnorm']['miou']:.4f}")
    out = ensure_dir(config.SEG_RESULTS_DIR) / "diagnosis.json"
    out.write_text(json.dumps(report, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
