"""Member 3: the two CNNs built from scratch, in the style of CNNModel from the course.

Both take a (N, 3, 64, 64) batch and return raw scores (logits) of shape (N, num_classes).
There is no softmax inside: CrossEntropyLoss applies it, and we apply softmax only to show
confidence."""
from torch import nn

import config


class BasicCNN(nn.Module):
    """Model A: Conv -> ReLU -> MaxPool, twice, then Flatten -> Linear (like the course CNN)."""

    def __init__(self, num_classes=len(config.EUROSAT_CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),      # 64 -> 32
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),      # 32 -> 16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ImprovedCNN(nn.Module):
    """Model B: deeper (three blocks with two convolutions each) and regularised with
    Dropout. Weight decay is set in the optimizer (see classification/train.py)."""

    def __init__(self, num_classes=len(config.EUROSAT_CLASSES), dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                            # 64 -> 32
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                            # 32 -> 16
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                            # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_classifier(name, num_classes=len(config.EUROSAT_CLASSES)):
    """Create a model by name: 'basic' (Model A) or 'improved' (Model B)."""
    models = {"basic": BasicCNN, "improved": ImprovedCNN}
    if name not in models:
        raise ValueError(f"Unknown classifier '{name}'. Choose from {list(models)}")
    return models[name](num_classes=num_classes)
