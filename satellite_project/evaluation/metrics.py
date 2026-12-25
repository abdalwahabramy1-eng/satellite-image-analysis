"""Metrics written with plain tensor operations (NOT in the course: confusion matrix,
precision, recall, F1, IoU, Dice). Everything is computed from one confusion matrix:
rows = true class, columns = predicted class."""
import torch


def confusion_matrix(predictions, labels, num_classes, ignore_index=None):
    """Count how often each (true, predicted) pair occurs. Works for images or pixels."""
    predictions = predictions.flatten().long()
    labels = labels.flatten().long()
    if ignore_index is not None:
        keep = labels != ignore_index
        predictions, labels = predictions[keep], labels[keep]
    pair_index = labels * num_classes + predictions
    return torch.bincount(pair_index, minlength=num_classes * num_classes).view(num_classes, num_classes)


def classification_metrics(matrix):
    """Accuracy, per-class accuracy (= recall), precision and F1 from a confusion matrix."""
    true_positive = matrix.diag().float()
    support = matrix.sum(dim=1).float()          # real images of each class
    predicted_count = matrix.sum(dim=0).float()  # images predicted as each class
    recall = true_positive / support.clamp(min=1)
    precision = true_positive / predicted_count.clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {
        "accuracy": (true_positive.sum() / matrix.sum().clamp(min=1)).item(),
        "per_class_accuracy": recall.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.long().tolist(),
        "macro_f1": f1.mean().item(),
    }


def format_classification_report(metrics, class_names):
    """Text table in the style of a classification report."""
    lines = [f"{'class':<22}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"]
    for index, name in enumerate(class_names):
        lines.append(f"{name:<22}{metrics['precision'][index]:>10.3f}{metrics['recall'][index]:>10.3f}"
                     f"{metrics['f1'][index]:>10.3f}{metrics['support'][index]:>10d}")
    total = sum(metrics["support"])
    macro = lambda key: sum(metrics[key]) / len(class_names)
    weighted = lambda key: sum(v * s for v, s in zip(metrics[key], metrics["support"])) / max(total, 1)
    lines.append("")
    lines.append(f"{'accuracy':<22}{'':>10}{'':>10}{metrics['accuracy']:>10.3f}{total:>10d}")
    lines.append(f"{'macro avg':<22}{macro('precision'):>10.3f}{macro('recall'):>10.3f}{macro('f1'):>10.3f}{total:>10d}")
    lines.append(f"{'weighted avg':<22}{weighted('precision'):>10.3f}{weighted('recall'):>10.3f}{weighted('f1'):>10.3f}{total:>10d}")
    return "\n".join(lines)


def most_confused_pairs(matrix, class_names, top=5):
    """The (true -> predicted) mistakes that happen most often, for the error analysis."""
    errors = matrix.clone()
    errors.fill_diagonal_(0)
    pairs = []
    for true in range(len(class_names)):
        for predicted in range(len(class_names)):
            if errors[true, predicted] > 0:
                pairs.append((class_names[true], class_names[predicted], int(errors[true, predicted])))
    return sorted(pairs, key=lambda pair: -pair[2])[:top]


def segmentation_metrics(matrix):
    """Pixel accuracy, per-class IoU, mean IoU and Dice score from a pixel confusion matrix.
    Classes that never appear (neither in truth nor prediction) are skipped in the means."""
    true_positive = matrix.diag().float()
    true_count = matrix.sum(dim=1).float()
    predicted_count = matrix.sum(dim=0).float()
    union = true_count + predicted_count - true_positive
    iou = torch.where(union > 0, true_positive / union.clamp(min=1), torch.full_like(union, float("nan")))
    dice_total = true_count + predicted_count
    dice = torch.where(dice_total > 0, 2 * true_positive / dice_total.clamp(min=1), torch.full_like(union, float("nan")))
    to_list = lambda tensor: [None if torch.isnan(v) else v.item() for v in tensor]
    return {
        "pixel_accuracy": (true_positive.sum() / matrix.sum().clamp(min=1)).item(),
        "per_class_iou": to_list(iou),
        "mean_iou": torch.nanmean(iou).item(),
        "per_class_dice": to_list(dice),
        "mean_dice": torch.nanmean(dice).item(),
    }
