import torch

import config
from segmentation.dataset import RandomRotate90, RandomScaleCrop, split_indices
from segmentation.model import UNet, load_checkpoint
from segmentation.train import dice_loss
from torchvision import tv_tensors


def test_crop_and_rotation_keep_image_and_mask_aligned():
    torch.manual_seed(0)
    mask = torch.zeros(1, 64, 64, dtype=torch.uint8)
    mask[:, :32, :40] = 4
    image = (mask * 50).repeat(3, 1, 1)
    for _ in range(30):
        i, m = RandomScaleCrop(32)(tv_tensors.Image(image), tv_tensors.Mask(mask))
        i, m = RandomRotate90()(i, m)
        assert i.shape[-2:] == m.shape[-2:] == (32, 32)
        assert set(m.unique().tolist()) <= {0, 4}                       # no blended labels
        agreement = ((i[0] > 100) == (m[0] == 4)).float().mean()
        assert agreement > 0.95                                         # only edge pixels differ


def test_block_split_is_contiguous_disjoint_and_reproducible():
    paths = [f"{d}_{n}.png" for d in ("Rural", "Urban") for n in range(100)]
    train, validation = split_indices(paths, "block")
    assert not set(train) & set(validation) and len(train) + len(validation) == 200
    for domain in ("Rural", "Urban"):
        ids = sorted(int(paths[i][:-4].split("_")[1]) for i in validation if paths[i].startswith(domain))
        assert ids == list(range(ids[0], ids[0] + 15))
    assert split_indices(paths, "block") == (train, validation)


def test_old_and_new_checkpoints_load_identically(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(1, 3, 64, 64)
    model = UNet().eval()
    torch.save(model.state_dict(), tmp_path / "old.pt")
    old = load_checkpoint(tmp_path / "old.pt", torch.device("cpu"))
    assert old.meta["tile_size"] == 256 and torch.equal(model(x), old(x))
    torch.save({"model": model.state_dict(), "meta": {"encoder": "none", "base": 16, "tile_size": 512}},
               tmp_path / "new.pt")
    new = load_checkpoint(tmp_path / "new.pt", torch.device("cpu"))
    assert new.meta["tile_size"] == 512 and torch.equal(model(x), new(x))


def test_dice_loss_values_and_ignore():
    mask = torch.tensor([[[0, 1], [config.IGNORE_INDEX, 1]]])
    perfect = torch.nn.functional.one_hot(torch.tensor([[[0, 1], [3, 1]]]), 7).permute(0, 3, 1, 2) * 100.0
    assert dice_loss(perfect, mask).item() < 1e-5
    wrong = torch.roll(perfect, 1, dims=1)
    assert dice_loss(wrong, mask).item() > 0.99
    assert dice_loss(perfect, torch.full((1, 2, 2), config.IGNORE_INDEX)).item() == 0
