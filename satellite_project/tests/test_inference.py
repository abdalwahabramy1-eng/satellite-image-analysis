import numpy as np
import pytest
import torch
from PIL import Image

import config
from classification.models import build_classifier
from inference.predict import load_classifier, load_unet, predict_class, predict_mask
from segmentation.model import UNet
from visualization.overlay import colorize_mask, overlay_mask, pixel_distribution


def test_missing_weights_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train first"):
        load_classifier("basic", torch.device("cpu"), tmp_path / "nothing.pt")
    with pytest.raises(FileNotFoundError, match="segmentation.train"):
        load_unet(torch.device("cpu"), tmp_path / "nothing.pt")


def test_state_dict_roundtrip_and_classification_output(tmp_path):
    """Weights here are random (never trained): this only checks save/load and output format."""
    for name in config.CLASSIFIER_NAMES:
        path = tmp_path / f"{name}.pt"
        torch.save(build_classifier(name).state_dict(), path)
        model = load_classifier(name, torch.device("cpu"), path)
        assert not model.training
        result = predict_class(model, Image.new("RGB", (100, 80), (10, 120, 30)), torch.device("cpu"))
        assert result["class_name"] in config.EUROSAT_CLASSES
        assert abs(sum(result["probabilities"].values()) - 1) < 1e-4
        assert result["confidence"] == max(result["probabilities"].values())


def test_segmentation_output_and_overlay(tmp_path):
    path = tmp_path / "unet.pt"
    torch.save(UNet().state_dict(), path)
    model = load_unet(torch.device("cpu"), path)
    result = predict_mask(model, Image.new("RGB", (300, 200), (90, 90, 90)), torch.device("cpu"))
    size = config.SEG_IMAGE_SIZE
    assert result["mask"].shape == (size, size) and result["mask"].max() < config.SEG_NUM_CLASSES
    assert colorize_mask(result["mask"]).shape == (size, size, 3)
    assert overlay_mask(result["image"], result["mask"]).shape == (size, size, 3)
    assert abs(sum(row["percent"] for row in pixel_distribution(result["mask"])) - 100) < 0.1
