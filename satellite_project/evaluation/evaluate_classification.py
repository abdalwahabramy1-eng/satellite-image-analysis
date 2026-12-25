"""Member 6: evaluate the trained classifiers on the TEST set (used once, at the end).

    python -m evaluation.evaluate_classification            # both models + comparison
    python -m evaluation.evaluate_classification --model basic

Saves in results/classification/: metrics JSON, classification report, confusion matrix,
training curves, sample predictions with confidence, misclassified images, model comparison.
Every number comes from running the saved weights on the test images."""
import argparse
import json

import torch
from torch import nn

import config
from classification.dataset import get_dataloaders
from classification.models import build_classifier
from classification.train import evaluate
from evaluation.metrics import (classification_metrics, confusion_matrix,
                                format_classification_report, most_confused_pairs)
from utils import ensure_dir, get_device
from visualization.plots import plot_bars, plot_confusion_matrix, plot_curves, plot_predictions


def collect_images(model, data_loader, device, want_wrong, limit=12):
    """Take images from the test loader (first batch(es)) with prediction and confidence."""
    images, labels, predictions, confidences = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch_images, batch_labels in data_loader:
            probabilities = torch.softmax(model(batch_images.to(device)), dim=1).cpu()
            confidence, predicted = probabilities.max(dim=1)
            for i in range(len(batch_labels)):
                is_wrong = predicted[i].item() != batch_labels[i].item()
                if is_wrong == want_wrong:
                    images.append(batch_images[i]); labels.append(batch_labels[i].item())
                    predictions.append(predicted[i].item()); confidences.append(confidence[i].item())
                if len(images) >= limit:
                    return images, labels, predictions, confidences
    return images, labels, predictions, confidences


def evaluate_model(name, test_loader, class_names, device):
    model = build_classifier(name).to(device)
    weights_path = config.CLASSIFIER_WEIGHTS[name]
    if not weights_path.exists():
        print(f"[skip] no weights for '{name}' ({weights_path}). Train it first.")
        return None
    model.load_state_dict(torch.load(weights_path, map_location=device))
    loss, accuracy, predictions, labels = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    matrix = confusion_matrix(predictions, labels, len(class_names))
    metrics = classification_metrics(matrix)
    metrics.update({"test_loss": loss, "confusion_matrix": matrix.tolist(),
                    "most_confused": most_confused_pairs(matrix, class_names)})
    report = format_classification_report(metrics, class_names)

    out = ensure_dir(config.CLS_RESULTS_DIR)
    (out / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
    (out / f"report_{name}.txt").write_text(report)
    plot_confusion_matrix(matrix, class_names, f"Confusion matrix - {name} CNN (test set)", out / f"confusion_{name}.png")
    history_path = out / f"history_{name}.json"
    if history_path.exists():
        plot_curves(json.loads(history_path.read_text()), ("train_loss", "val_loss"), ("train_acc", "val_acc"),
                    f"{name} CNN", out / f"curves_{name}.png")
    for want_wrong, file_name, title in ((False, f"predictions_{name}.png", "samples"), (True, f"errors_{name}.png", "errors")):
        images, true, predicted, confidence = collect_images(model, test_loader, device, want_wrong)
        if images:
            plot_predictions(images, true, predicted, confidence, class_names, title, out / file_name)
    print(f"\n=== {name} CNN | test loss {loss:.4f} | test accuracy {accuracy:.2%} ===\n{report}")
    print("most confused (true, predicted, count):", metrics["most_confused"])
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=config.CLASSIFIER_NAMES + ["all"], default="all")
    parser.add_argument("--data_dir", default=None)
    arguments = parser.parse_args()
    device = get_device()
    _, _, test_loader, class_names = get_dataloaders(arguments.data_dir)
    names = config.CLASSIFIER_NAMES if arguments.model == "all" else [arguments.model]
    results = {name: evaluate_model(name, test_loader, class_names, device) for name in names}
    results = {name: metrics for name, metrics in results.items() if metrics}

    if len(results) > 1:
        comparison = {name: {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "test_loss": m["test_loss"]}
                      for name, m in results.items()}
        (config.CLS_RESULTS_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2))
        plot_bars(class_names, {name: m["per_class_accuracy"] for name, m in results.items()},
                  "per-class accuracy", "Model A (basic) vs Model B (improved)", config.CLS_RESULTS_DIR / "comparison_per_class.png")
        print("\nComparison:", json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
