"""Download EuroSAT RGB (27,000 images, 64x64, 10 classes, about 90 MB) with torchvision.

    python -m classification.download_data

The images are stored in data/eurosat/2750/<class_name>/*.jpg, ready for ImageFolder."""
from torchvision import datasets

import config


if __name__ == "__main__":
    dataset = datasets.EuroSAT(root=str(config.DATA_DIR), download=True)
    print("Downloaded", len(dataset), "images. Classes:", dataset.classes)
