"""Interface used by the GUI and by scripts. Members 3 and 5 provide the weights, Member 7 calls these.

    model = load_classifier("basic");  result = predict_class(model, pil_image)
    model = load_unet();               result = predict_mask(model, pil_image)

Both use model.eval() and torch.no_grad(). If a weights file is missing, a clear
FileNotFoundError tells the user which training command to run (nothing is faked)."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

import config
from classification.dataset import get_eval_transform
from classification.models import build_classifier
from segmentation.model import load_checkpoint
from utils import get_device


def _load_weights(model, weights_path, train_command, device):
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights_path}\nTrain first with:  {train_command}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def load_classifier(name, device=None, weights_path=None):
    device = device or get_device()
    path = weights_path or config.CLASSIFIER_WEIGHTS[name]
    return _load_weights(build_classifier(name), path, f"python -m classification.train --model {name}", device)


def load_unet(device=None, weights_path=None):
    device = device or get_device()
    path = weights_path or config.UNET_WEIGHTS
    if not path.exists():
        raise FileNotFoundError(f"Trained weights not found: {path}\nTrain first with:  python -m segmentation.train")
    return load_checkpoint(path, device)


def predict_class(model, image, device=None):
    """PIL image -> predicted class, confidence (softmax probability) and all probabilities.
    The image is resized to 64x64 like the EuroSAT training images."""
    device = device or get_device()
    tensor = get_eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = F.softmax(model(tensor), dim=1)[0].cpu()
    confidence, index = probabilities.max(dim=0)
    return {
        "class_name": config.EUROSAT_CLASSES[index.item()],
        "confidence": confidence.item(),
        "probabilities": {name: probabilities[i].item() for i, name in enumerate(config.EUROSAT_CLASSES)},
    }


def predict_mask(model, image, device=None):
    """PIL image -> dict with the resized RGB image (uint8) and the predicted mask (class ids
    0..6), both at the checkpoint's tile size (512 new, 256 old). Resizing matches segmentation/prepare_data.py (bilinear)."""
    device = device or get_device()
    size = getattr(model, "meta", {}).get("tile_size", config.SEG_TILE_SIZE)
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    to_input = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                           v2.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD)])
    tensor = to_input(resized).unsqueeze(0).to(device)
    with torch.no_grad():
        mask = model(tensor).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    return {"image": np.array(resized), "mask": mask}
