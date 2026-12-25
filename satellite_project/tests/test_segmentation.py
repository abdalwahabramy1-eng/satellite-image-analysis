import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import tv_tensors

import config
from segmentation.dataset import (SegmentationDataset, get_eval_transform, get_segmentation_dataloaders,
                                  get_train_transform)
from segmentation.model import UNet
from segmentation.prepare_data import find_pairs, prepare_split


def test_pairs_are_found_and_prepared(fake_loveda_raw, tmp_path):
    pairs = find_pairs(fake_loveda_raw / "Train")
    assert len(pairs) == 20
    count, pixels = prepare_split(fake_loveda_raw / "Train", tmp_path / "out", size=32)
    assert count == 20 and pixels.sum() == 20 * 32 * 32
    mask = np.array(Image.open(next((tmp_path / "out" / "masks").glob("*.png"))))
    assert mask.shape == (32, 32) and mask.max() <= 7           # nearest resize keeps valid ids


def test_missing_mask_is_detected(fake_loveda_raw):
    next((fake_loveda_raw / "Train").rglob("masks_png")).joinpath("0.png").unlink()
    with pytest.raises(FileNotFoundError):
        find_pairs(fake_loveda_raw / "Train")


def test_mask_labels_are_shifted_and_ignore_index_used(prepared_loveda):
    dataset = SegmentationDataset(prepared_loveda / "Train", transform=get_eval_transform())
    image, mask = dataset[0]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert mask.shape == (32, 32) and mask.dtype == torch.long
    values = set(mask.unique().tolist())
    assert values <= set(range(7)) | {config.IGNORE_INDEX}
    raw = np.array(Image.open(dataset.mask_paths[0]))
    assert ((mask == config.IGNORE_INDEX).numpy() == (raw == 0)).all()


def test_geometric_transforms_move_image_and_mask_together():
    """Red channel of the image = mask * 30 (built directly, no resizing), so after any
    random flip the relation must still hold: image and mask were flipped identically."""
    from torchvision.transforms import v2
    flips = v2.Compose([v2.RandomHorizontalFlip(p=0.5), v2.RandomVerticalFlip(p=0.5)])
    torch.manual_seed(0)
    raw_mask = torch.randint(0, 8, (1, 16, 16), dtype=torch.uint8)
    raw_image = (raw_mask * 30).repeat(3, 1, 1)
    changed = 0
    for _ in range(20):
        image, mask = flips(tv_tensors.Image(raw_image.clone()), tv_tensors.Mask(raw_mask.clone()))
        assert (image[0].long() == mask[0].long() * 30).all()
        changed += not torch.equal(mask.as_subclass(torch.Tensor), raw_mask)
    assert changed > 0          # the flips really happened


def test_color_transforms_never_change_the_mask(prepared_loveda):
    plain = SegmentationDataset(prepared_loveda / "Train", transform=get_eval_transform())
    augmented = SegmentationDataset(prepared_loveda / "Train", transform=v2_color_only())
    assert torch.equal(plain[0][1], augmented[0][1])


def v2_color_only():
    from torchvision.transforms import v2
    return v2.Compose([v2.ColorJitter(brightness=0.5, contrast=0.5),
                       v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True),
                       v2.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD)])


def test_nearest_resize_keeps_class_ids():
    from torchvision.transforms import v2
    mask = tv_tensors.Mask(torch.randint(0, 8, (1, 64, 64), dtype=torch.uint8))
    resized = v2.Resize((32, 32))(mask)
    assert set(resized.unique().tolist()) <= set(mask.unique().tolist())


def test_loaders_and_split(prepared_loveda):
    train_loader, validation_loader, test_loader = get_segmentation_dataloaders(prepared_loveda, batch_size=4)
    assert len(train_loader.dataset) + len(validation_loader.dataset) == 20
    assert not set(train_loader.dataset.indices) & set(validation_loader.dataset.indices)
    assert len(test_loader.dataset) == 12
    images, masks = next(iter(train_loader))
    assert images.shape == (4, 3, 32, 32) and masks.shape == (4, 32, 32)


def test_unet_shapes_and_overfits_one_batch():
    torch.manual_seed(0)
    model = UNet(base=8)
    images = torch.randn(2, 3, 32, 32)
    masks = torch.randint(0, 7, (2, 32, 32))
    scores = model(images)
    assert scores.shape == (2, 7, 32, 32)
    loss_function = nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    first = loss_function(scores, masks).item()
    for _ in range(40):
        loss = loss_function(model(images), masks)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert loss.item() < first * 0.5
