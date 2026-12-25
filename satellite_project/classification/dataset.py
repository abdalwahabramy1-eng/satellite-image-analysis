"""Member 1 + 2: EuroSAT loading, preprocessing, augmentation and the train/val/test split.

Follows the torchvision notebook: ImageFolder, transforms.v2, random_split with a seeded
generator, a plain (un-augmented) copy of the data for validation and test, DataLoader."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets
from torchvision.transforms import v2

import config


def find_eurosat_root(data_dir=None):
    """Return the folder that directly contains the 10 class folders."""
    search_folders = [Path(data_dir)] if data_dir else config.EUROSAT_CANDIDATE_DIRS + [config.DATA_DIR]
    has_all_classes = lambda folder: all((folder / name).is_dir() for name in config.EUROSAT_CLASSES)
    for folder in search_folders:
        if folder.is_dir() and has_all_classes(folder):
            return folder
    for folder in search_folders:          # one more try: look inside sub-folders
        if folder.is_dir():
            for forest_folder in folder.rglob("Forest"):
                if has_all_classes(forest_folder.parent):
                    return forest_folder.parent
    raise FileNotFoundError(
        "EuroSAT images not found. Run:  python -m classification.download_data   (see README, step 2)")


def get_train_transform(image_size=config.CLS_IMAGE_SIZE):
    """Preprocessing + random augmentation. Flips are valid for satellite images: a mirrored
    field or river keeps its class (unlike a mirrored digit in MNIST)."""
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((image_size, image_size)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD),
    ])


def get_eval_transform(image_size=config.CLS_IMAGE_SIZE):
    """Fixed preprocessing only: used for validation, test and for GUI predictions."""
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((image_size, image_size)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD),
    ])


def get_dataloaders(data_dir=None, batch_size=config.CLS_BATCH_SIZE, seed=config.SEED):
    """Returns train_loader, validation_loader, test_loader and the list of class names.

    The split is made once on image indices, so no image is in two sets (no leakage).
    Only the training images are augmented. num_workers stays 0 (Windows, as in the course)."""
    root = find_eurosat_root(data_dir)
    augmented_data = datasets.ImageFolder(root, transform=get_train_transform())
    plain_data = datasets.ImageFolder(root, transform=get_eval_transform())

    total = len(plain_data)
    train_size = int(config.CLS_TRAIN_FRACTION * total)
    validation_size = int(config.CLS_VALIDATION_FRACTION * total)
    test_size = total - train_size - validation_size
    train_split, validation_split, test_split = random_split(
        augmented_data, [train_size, validation_size, test_size],
        generator=torch.Generator().manual_seed(seed))

    train_data = train_split
    validation_data = Subset(plain_data, validation_split.indices)
    test_data = Subset(plain_data, test_split.indices)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=256)
    test_loader = DataLoader(test_data, batch_size=256)
    return train_loader, validation_loader, test_loader, plain_data.classes


def class_counts(data_dir=None):
    """Number of images per class (for the class-distribution plot)."""
    data = datasets.ImageFolder(find_eurosat_root(data_dir))
    return data.classes, torch.bincount(torch.tensor(data.targets), minlength=len(data.classes))


def compute_mean_std(data_dir=None):
    """Channel mean and std of the raw images (course method: statistics of the data)."""
    to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    data = datasets.ImageFolder(find_eurosat_root(data_dir), transform=to_tensor)
    loader = DataLoader(data, batch_size=512)
    pixel_sum, pixel_square_sum, pixel_count = torch.zeros(3), torch.zeros(3), 0
    for images, _ in loader:
        pixel_sum += images.sum(dim=(0, 2, 3))
        pixel_square_sum += (images ** 2).sum(dim=(0, 2, 3))
        pixel_count += images.shape[0] * images.shape[2] * images.shape[3]
    mean = pixel_sum / pixel_count
    std = (pixel_square_sum / pixel_count - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()
