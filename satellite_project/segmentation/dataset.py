"""Member 4: segmentation Dataset and DataLoaders (images AND masks).

Custom Dataset like the one in Part 2 of the course, with transforms.v2 like the torchvision
notebook. The image and the mask are wrapped in tv_tensors.Image / tv_tensors.Mask, so one
call transform(image, mask) applies every geometric transform (flip, ...) identically to both,
while Normalize and ColorJitter only touch the image and Resize uses nearest-neighbour
interpolation for the mask. (tv_tensors is NOT in the course; see docs/COURSE_MAPPING.md.)"""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import tv_tensors
from torchvision.transforms import v2

import config


class RandomScaleCrop(v2.Transform):
    """Cut a random square of side crop/scale and resize it to crop x crop.
    Image (bilinear) and mask (nearest) get exactly the same window."""

    def __init__(self, crop, scale_range=config.SEG_SCALE_RANGE):
        super().__init__()
        self.crop, self.scale_range = crop, scale_range

    def forward(self, image, mask):
        height, width = image.shape[-2:]
        crop = min(self.crop, height, width)
        scale = torch.empty(1).uniform_(*self.scale_range).item()
        side = min(max(int(round(crop / scale)), 16), height, width)
        top = torch.randint(0, height - side + 1, (1,)).item()
        left = torch.randint(0, width - side + 1, (1,)).item()
        F = v2.functional
        image = F.resized_crop(image, top, left, side, side, [crop, crop],
                               interpolation=v2.InterpolationMode.BILINEAR, antialias=True)
        mask = F.resized_crop(mask, top, left, side, side, [crop, crop],
                              interpolation=v2.InterpolationMode.NEAREST)
        return image, mask


class RandomRotate90(v2.Transform):
    def forward(self, image, mask):
        turns = torch.randint(0, 4, (1,)).item()
        rotate = lambda x: type(x)(torch.rot90(x.as_subclass(torch.Tensor), turns, dims=(-2, -1)).contiguous())
        return rotate(image), rotate(mask)


def get_train_transform(crop=config.SEG_IMAGE_SIZE):
    return v2.Compose([
        RandomScaleCrop(crop),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        RandomRotate90(),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),   # image only
        v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True),
        v2.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD),               # image only
    ])


def get_eval_transform():
    return v2.Compose([
        v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True),
        v2.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD),
    ])


class SegmentationDataset(Dataset):
    """Returns (image, mask): image float (3, H, W), mask long (H, W) with class ids 0..6
    and IGNORE_INDEX (255) where LoveDA has no label (original value 0)."""

    def __init__(self, split_dir, transform=None):
        image_paths = sorted((Path(split_dir) / "images").glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"No images in {split_dir}/images. Run: python -m segmentation.prepare_data")
        self.image_paths = image_paths
        self.mask_paths = [Path(split_dir) / "masks" / path.name for path in image_paths]
        for mask_path in self.mask_paths:
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing mask {mask_path}")
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = tv_tensors.Image(v2.functional.pil_to_tensor(Image.open(self.image_paths[index]).convert("RGB")))
        mask = tv_tensors.Mask(v2.functional.pil_to_tensor(Image.open(self.mask_paths[index])))
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        image = image.as_subclass(torch.Tensor)
        mask = mask.as_subclass(torch.Tensor).squeeze(0).long() - 1    # 1..7 -> 0..6, 0 -> -1
        mask = torch.where(mask < 0, torch.full_like(mask, config.IGNORE_INDEX), mask)
        return image, mask


def tile_key(path):
    """'Rural_12.png' -> ('Rural', 12), so that tiles sort by domain and NUMERIC id."""
    domain, _, number = Path(path).stem.partition("_")
    return (domain, int(number)) if number.isdigit() else (Path(path).stem, 0)


def split_indices(image_paths, mode="block", fraction=config.SEG_VALIDATION_FRACTION, seed=config.SEED):
    """Train / validation indices inside the official Train split.

    'block'  : one contiguous run of tile ids per domain is held out. Tiles with neighbouring
               ids are likely from the same area, so this reduces (not removes) spatial leakage.
    'random' : the original behaviour, kept to reproduce old runs."""
    total = len(image_paths)
    generator = torch.Generator().manual_seed(seed)
    if mode == "random":
        validation_size = int(fraction * total)
        train, validation = random_split(range(total), [total - validation_size, validation_size],
                                         generator=generator)
        return list(train.indices), list(validation.indices)
    if mode != "block":
        raise ValueError("split must be 'block' or 'random'")
    domains = {}
    for index, path in enumerate(image_paths):
        domains.setdefault(tile_key(path)[0].split(".")[0], []).append(index)
    if len(domains) > 4:                      # names without a domain prefix: one group
        domains = {"all": list(range(total))}
    validation = []
    for name in sorted(domains):
        indices = sorted(domains[name], key=lambda i: tile_key(image_paths[i]))
        size = max(1, int(round(fraction * len(indices))))
        start = torch.randint(0, len(indices) - size + 1, (1,), generator=generator).item()
        validation += indices[start:start + size]
    held_out = set(validation)
    return [i for i in range(total) if i not in held_out], validation


def get_segmentation_dataloaders(data_dir=None, batch_size=config.SEG_BATCH_SIZE, seed=config.SEED,
                                 split="block", crop=config.SEG_IMAGE_SIZE, num_workers=0,
                                 eval_batch_size=config.SEG_EVAL_BATCH_SIZE):
    """train / validation come from the official Train split (see split_indices). The last loader
    is the official LoveDA Val split: different districts, used only for the final report."""
    data_dir = Path(data_dir) if data_dir else config.LOVEDA_DIR
    augmented_data = SegmentationDataset(data_dir / "Train", transform=get_train_transform(crop))
    plain_data = SegmentationDataset(data_dir / "Train", transform=get_eval_transform())
    train_indices, validation_indices = split_indices(plain_data.image_paths, split, seed=seed)
    train_data = Subset(augmented_data, train_indices)
    validation_data = Subset(plain_data, validation_indices)
    test_data = SegmentationDataset(data_dir / "Val", transform=get_eval_transform())

    options = {"num_workers": num_workers, "pin_memory": torch.cuda.is_available(),
               "persistent_workers": num_workers > 0}
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              drop_last=len(train_data) > batch_size,
                              generator=torch.Generator().manual_seed(seed), **options)
    validation_loader = DataLoader(validation_data, batch_size=eval_batch_size, **options)
    test_loader = DataLoader(test_data, batch_size=eval_batch_size, **options)
    return train_loader, validation_loader, test_loader


def class_pixel_counts(dataset):
    """Pixels of every class in the (training) masks, to weight the loss."""
    counts = torch.zeros(config.SEG_NUM_CLASSES)
    for _, mask in DataLoader(dataset, batch_size=16):
        valid = mask[mask != config.IGNORE_INDEX]
        counts += torch.bincount(valid, minlength=config.SEG_NUM_CLASSES).float()
    return counts
