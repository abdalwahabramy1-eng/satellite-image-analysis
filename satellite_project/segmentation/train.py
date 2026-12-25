"""Member 5: train the U-Net.   python -m segmentation.train --epochs 30

Random 256 crops from 512 tiles; validation on whole tiles. Loss: CrossEntropyLoss with
ignore_index (optional class weights and soft Dice). Every run gets its own folder in
weights/runs/ with best.pt, last.pt, history.json and settings; the best model (by
validation mIoU) is also copied to weights/unet.pt after backing up the old one."""
import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import config
from evaluation.metrics import confusion_matrix, segmentation_metrics
from segmentation.dataset import class_pixel_counts, get_segmentation_dataloaders
from segmentation.model import UNet
from utils import count_parameters, ensure_dir, get_device, set_seed


def dice_loss(scores, masks):
    """Soft Dice over the labelled pixels, averaged over classes present in the batch."""
    valid = masks != config.IGNORE_INDEX
    probabilities = scores.float().softmax(dim=1) * valid.unsqueeze(1)
    target = F.one_hot(torch.where(valid, masks, 0), scores.shape[1]).permute(0, 3, 1, 2) * valid.unsqueeze(1)
    intersection = (probabilities * target).sum(dim=(0, 2, 3))
    totals = probabilities.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
    present = target.sum(dim=(0, 2, 3)) > 0
    if not present.any():
        return scores.sum() * 0
    return 1 - (2 * intersection[present] / totals[present].clamp(min=1e-6)).mean()


def train_one_epoch(model, data_loader, loss_function, optimizer, device, scheduler=None,
                    dice_weight=0.0, scaler=None, clip=5.0):
    model.train()
    total_loss, batches = 0.0, 0
    use_amp = scaler is not None and scaler.is_enabled()
    for batch_images, batch_masks in data_loader:
        batch_images, batch_masks = batch_images.to(device), batch_masks.to(device)
        if (batch_masks == config.IGNORE_INDEX).all():
            continue                                  # CrossEntropy would be NaN
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=use_amp):
            scores = model(batch_images)
            loss = loss_function(scores, batch_masks)
        if dice_weight:
            loss = loss + dice_weight * dice_loss(scores, batch_masks)
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is NaN/Inf. Run again without --amp or with a lower --lr.")
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        batches += 1
    return total_loss / max(batches, 1)


def evaluate(model, data_loader, loss_function, device):
    """Returns the mean loss per labelled pixel (batch size does not change it) and the
    pixel confusion matrix. For class-weighted losses the mean is per batch."""
    model.eval()
    total_loss, total_pixels = 0.0, 0
    matrix = torch.zeros(config.SEG_NUM_CLASSES, config.SEG_NUM_CLASSES, dtype=torch.long)
    with torch.no_grad():
        for batch_images, batch_masks in data_loader:
            batch_images, batch_masks = batch_images.to(device), batch_masks.to(device)
            scores = model(batch_images)
            pixels = int((batch_masks != config.IGNORE_INDEX).sum())
            if pixels:
                total_loss += loss_function(scores, batch_masks).item() * pixels
                total_pixels += pixels
            matrix += confusion_matrix(scores.argmax(dim=1).cpu(), batch_masks.cpu(),
                                       config.SEG_NUM_CLASSES, ignore_index=config.IGNORE_INDEX)
    return total_loss / max(total_pixels, 1), matrix


def backup(path):
    """Rename nothing, delete nothing: copy an existing file next to itself with a timestamp."""
    path = Path(path)
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        shutil.copy2(path, path.with_name(f"{path.stem}.backup-{stamp}{path.suffix}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=None, help="default 1e-3")
    parser.add_argument("--batch_size", type=int, default=config.SEG_BATCH_SIZE)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--split", choices=["block", "random"], default="block")
    parser.add_argument("--class_weights", choices=["none", "sqrt"], default="none")
    parser.add_argument("--dice_weight", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true", help="mixed precision (less VRAM)")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--resume", default=None, help="path to a last.pt")
    arguments = parser.parse_args()
    lr = arguments.lr or 1e-3

    set_seed(arguments.seed)
    device = get_device()
    train_loader, validation_loader, _ = get_segmentation_dataloaders(
        arguments.data_dir, arguments.batch_size, seed=arguments.seed, split=arguments.split,
        num_workers=arguments.num_workers)
    data_dir = Path(arguments.data_dir) if arguments.data_dir else config.LOVEDA_DIR
    info_path = data_dir / "dataset_info.json"
    tile_size = json.loads(info_path.read_text())["size"] if info_path.exists() else config.SEG_TILE_SIZE

    weights = None
    if arguments.class_weights == "sqrt":
        counts = class_pixel_counts(train_loader.dataset)
        weights = (counts.sum() / (config.SEG_NUM_CLASSES * counts.clamp(min=1))).sqrt()
        print("class weights", [round(w, 2) for w in weights.tolist()])
        weights = weights.to(device)
    loss_function = nn.CrossEntropyLoss(weight=weights, ignore_index=config.IGNORE_INDEX)
    validation_loss_function = nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_steps = max(1, arguments.epochs * len(train_loader))
    warmup = min(len(train_loader), total_steps // 10) or 1
    schedule = lambda step: (step + 1) / warmup if step < warmup else \
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total_steps - warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler(device.type, enabled=arguments.amp and device.type == "cuda")

    meta = {"encoder": "none", "base": config.SEG_BASE_CHANNELS, "tile_size": tile_size,
            "split": arguments.split, "seed": arguments.seed}
    history = {"train_loss": [], "val_loss": [], "val_pixel_acc": [], "val_miou": [], "lr": []}
    best_miou, start = -1.0, 0
    if arguments.resume:
        state = torch.load(arguments.resume, map_location=device, weights_only=True)
        saved = state["settings"]
        if saved.get("encoder", "none") != "none" or \
                (saved["epochs"], saved["split"], saved["seed"], saved["batch_size"]) != \
                (arguments.epochs, arguments.split, arguments.seed, arguments.batch_size):
            raise ValueError(f"--resume needs the same settings as the original run: {saved}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_miou, start = state["history"], state["best_miou"], state["epoch"] + 1
        run_dir = Path(arguments.resume).parent
    else:
        name = arguments.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = config.WEIGHTS_DIR / "runs" / name
        if (run_dir / "best.pt").exists():
            raise FileExistsError(f"{run_dir} already holds a run; choose another --run_name")
    ensure_dir(run_dir)
    settings = {**vars(arguments), "encoder": "none", "lr": lr}
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    print(f"device {device} | parameters {count_parameters(model):,} | train tiles {len(train_loader.dataset)} "
          f"| val tiles {len(validation_loader.dataset)} | run {run_dir}")

    for epoch in range(start, arguments.epochs):
        train_loss = train_one_epoch(model, train_loader, loss_function, optimizer, device,
                                     scheduler, arguments.dice_weight, scaler)
        validation_loss, matrix = evaluate(model, validation_loader, validation_loss_function, device)
        metrics = segmentation_metrics(matrix)
        for key, value in zip(history, (train_loss, validation_loss, metrics["pixel_accuracy"],
                                        metrics["mean_iou"], optimizer.param_groups[0]["lr"])):
            history[key].append(value)
        if metrics["mean_iou"] > best_miou:
            best_miou = metrics["mean_iou"]
            torch.save({"model": model.state_dict(), "meta": meta}, run_dir / "best.pt")
        torch.save({"model": model.state_dict(), "meta": meta, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
                    "best_miou": best_miou, "epoch": epoch, "settings": settings}, run_dir / "last.pt")
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch + 1}/{arguments.epochs} | train loss {train_loss:.4f} | val CE {validation_loss:.4f} | "
              f"val pixel acc {metrics['pixel_accuracy']:.2%} | val mIoU {metrics['mean_iou']:.4f}")

    ensure_dir(config.SEG_RESULTS_DIR)
    backup(config.UNET_WEIGHTS)
    shutil.copy2(run_dir / "best.pt", config.UNET_WEIGHTS)
    backup(config.SEG_RESULTS_DIR / "history_unet.json")
    shutil.copy2(run_dir / "history.json", config.SEG_RESULTS_DIR / "history_unet.json")
    print(f"Best validation mIoU {best_miou:.4f}. Weights: {config.UNET_WEIGHTS}")


if __name__ == "__main__":
    main()
