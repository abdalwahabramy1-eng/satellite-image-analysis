import pytest
import torch
from evaluation.metrics import (classification_metrics, confusion_matrix, most_confused_pairs,
                                segmentation_metrics)


def test_confusion_matrix_and_classification_metrics():
    labels = torch.tensor([0, 0, 0, 1, 1, 2])
    predictions = torch.tensor([0, 0, 1, 1, 1, 0])
    matrix = confusion_matrix(predictions, labels, 3)
    assert matrix.tolist() == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    metrics = classification_metrics(matrix)
    assert abs(metrics["accuracy"] - 4 / 6) < 1e-6
    assert metrics["per_class_accuracy"] == pytest.approx([2 / 3, 1.0, 0.0], abs=1e-6)
    assert abs(metrics["precision"][0] - 2 / 3) < 1e-6
    assert abs(metrics["f1"][1] - 0.8) < 1e-6
    assert most_confused_pairs(matrix, ["a", "b", "c"], top=1)[0][2] == 1


def test_segmentation_metrics_and_ignore_index():
    truth = torch.tensor([[0, 0, 1, 255], [1, 1, 2, 255]])
    predicted = torch.tensor([[0, 1, 1, 0], [1, 1, 2, 2]])
    matrix = confusion_matrix(predicted, truth, 3, ignore_index=255)
    assert matrix.sum() == 6                       # the two ignored pixels are not counted
    metrics = segmentation_metrics(matrix)
    assert abs(metrics["pixel_accuracy"] - 5 / 6) < 1e-6
    assert abs(metrics["per_class_iou"][0] - 0.5) < 1e-6          # TP 1, FP 0, FN 1
    assert abs(metrics["per_class_iou"][1] - 0.75) < 1e-6          # TP 3, FP 1, FN 0
    assert abs(metrics["per_class_dice"][0] - 2 / 3) < 1e-6
    assert abs(metrics["per_class_dice"][1] - 6 / 7) < 1e-6
    assert abs(metrics["mean_iou"] - (0.5 + 0.75 + 1.0) / 3) < 1e-6


def test_absent_class_is_skipped_in_mean_iou():
    matrix = confusion_matrix(torch.tensor([0, 1]), torch.tensor([0, 1]), 3)
    metrics = segmentation_metrics(matrix)
    assert metrics["per_class_iou"][2] is None and metrics["mean_iou"] == 1.0
