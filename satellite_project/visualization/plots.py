"""Matplotlib figures for EDA, training curves, evaluation and segmentation results.

Every function takes an optional ``save_path``: a path saves the figure as a PNG file,
None shows it on screen (like ``plt.show()`` in the course notebooks).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import config
from utils import ensure_dir
from visualization.overlay import colorize_mask


def finish_figure(save_path):
    plt.tight_layout()
    if save_path is None:
        plt.show()
    else:
        ensure_dir(Path(save_path).parent)
        plt.savefig(save_path, dpi=120)
        plt.close()


def denormalize(image):
    """Undo Normalize so that a (3, H, W) tensor can be displayed."""
    mean = torch.tensor(config.IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGE_STD).view(3, 1, 1)
    return (image.cpu() * std + mean).clamp(0, 1)


def show_images(images, titles, columns=6, save_path=None):
    """Grid of (C, H, W) tensors with values in [0, 1] (same helper as the course)."""
    rows = (len(images) + columns - 1) // columns
    plt.figure(figsize=(2 * columns, 2.2 * rows))
    for position, (image, title) in enumerate(zip(images, titles), 1):
        plt.subplot(rows, columns, position)
        plt.imshow(image.permute(1, 2, 0).squeeze(), cmap="gray")
        plt.title(title, fontsize=8)
        plt.axis("off")
    finish_figure(save_path)


def plot_class_distribution(class_names, counts, title="Class distribution", save_path=None):
    plt.figure(figsize=(9, 4))
    bars = plt.bar(class_names, counts, color="steelblue")
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(int(count)), ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("number of samples")
    plt.title(title)
    finish_figure(save_path)


def plot_curves(history, loss_keys, metric_keys, title, save_path=None):
    """Left: loss curves. Right: metric curves (accuracy, mIoU, ...). history = dict of lists."""
    epochs = range(1, len(history[loss_keys[0]]) + 1)
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    for key in loss_keys:
        plt.plot(epochs, history[key], label=key)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title(title + " - loss")
    plt.subplot(1, 2, 2)
    for key in metric_keys:
        plt.plot(epochs, history[key], label=key)
    plt.xlabel("epoch"); plt.ylabel("score"); plt.legend(); plt.title(title + " - metrics")
    finish_figure(save_path)


def plot_confusion_matrix(matrix, class_names, title="Confusion matrix", save_path=None):
    """Rows = true class, columns = predicted class. Shown as row-normalised percentages."""
    matrix = matrix.float()
    normalized = matrix / matrix.sum(dim=1, keepdim=True).clamp(min=1)
    plt.figure(figsize=(8, 7))
    plt.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="fraction of true class")
    plt.xticks(range(len(class_names)), class_names, rotation=60, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            color = "white" if normalized[row, column] > 0.5 else "black"
            plt.text(column, row, int(matrix[row, column]), ha="center", va="center", color=color, fontsize=7)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(title)
    finish_figure(save_path)


def plot_predictions(images, true_labels, predictions, confidences, class_names, title="", save_path=None, columns=6):
    """Normalised image tensors with predicted class, confidence and true class as titles."""
    shown = [denormalize(image) for image in images]
    titles = []
    for true, predicted, confidence in zip(true_labels, predictions, confidences):
        mark = "OK" if true == predicted else "WRONG"
        titles.append(f"{mark}\npred {class_names[predicted]} ({confidence:.0%})\ntrue {class_names[true]}")
    show_images(shown, titles, columns=columns, save_path=save_path)


def plot_bars(names, values_by_label, ylabel, title, save_path=None):
    """Grouped bars, e.g. per-class accuracy of Model A and Model B side by side."""
    width = 0.8 / len(values_by_label)
    positions = np.arange(len(names))
    plt.figure(figsize=(10, 4))
    for offset, (label, values) in enumerate(values_by_label.items()):
        plt.bar(positions + offset * width, values, width, label=label)
    plt.xticks(positions + 0.4 - width / 2, names, rotation=45, ha="right")
    plt.ylabel(ylabel); plt.title(title); plt.legend()
    finish_figure(save_path)


def plot_segmentation_samples(images, true_masks, predicted_masks, save_path=None):
    """One row per sample: original image | ground-truth mask | predicted mask."""
    rows = len(images)
    plt.figure(figsize=(9, 3 * rows))
    for row in range(rows):
        panels = [
            ("image", denormalize(images[row]).permute(1, 2, 0).numpy()),
            ("ground truth", colorize_mask(true_masks[row].numpy())),
            ("prediction", colorize_mask(predicted_masks[row].numpy())),
        ]
        for column, (name, panel) in enumerate(panels):
            plt.subplot(rows, 3, row * 3 + column + 1)
            plt.imshow(panel); plt.axis("off"); plt.title(name, fontsize=9)
    finish_figure(save_path)
