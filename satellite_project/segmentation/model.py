"""Member 5: a lightweight U-Net written with nn.Module and nn.Sequential.

NOT in the course (documented in docs/COURSE_MAPPING.md): ConvTranspose2d (learned
up-sampling), torch.cat skip connections and BatchNorm2d (used because a 4-level network
trained from scratch is much more stable with it).

Shapes for a (N, 3, 256, 256) input and base=16:
    encoder  : 16x256 -> pool -> 32x128 -> pool -> 64x64 -> pool -> 128x32     (feature extraction)
    bottom   : pool -> 256x16                                                   (most abstract features)
    decoder  : up to 128x32 (+ skip) -> 64x64 (+ skip) -> 32x128 (+ skip) -> 16x256 (+ skip)
    output   : 1x1 convolution -> (N, num_classes, 256, 256): one score per class per pixel
The input height and width must be divisible by 16 (four poolings)."""
import torch
from torch import nn

import config


class DoubleConv(nn.Module):
    """Conv -> BatchNorm -> ReLU, twice. Padding 1 keeps the size."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=config.SEG_NUM_CLASSES, base=config.SEG_BASE_CHANNELS):
        super().__init__()
        # Encoder: each level doubles the channels, pooling halves the size
        self.encoder1 = DoubleConv(in_channels, base)
        self.encoder2 = DoubleConv(base, base * 2)
        self.encoder3 = DoubleConv(base * 2, base * 4)
        self.encoder4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottom = DoubleConv(base * 8, base * 16)
        # Decoder: ConvTranspose2d doubles the size, the skip connection adds encoder features
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(base * 2, base)
        self.output = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        x = self.bottom(self.pool(skip4))
        x = self.decoder4(torch.cat([self.up4(x), skip4], dim=1))    # skip connection
        x = self.decoder3(torch.cat([self.up3(x), skip3], dim=1))
        x = self.decoder2(torch.cat([self.up2(x), skip2], dim=1))
        x = self.decoder1(torch.cat([self.up1(x), skip1], dim=1))
        return self.output(x)      # raw scores; CrossEntropyLoss applies softmax


def load_checkpoint(path, device):
    """Load a new checkpoint {"model", "meta"} or an old bare state_dict (from 256 tiles)."""
    data = torch.load(path, map_location=device, weights_only=True)
    if "model" in data and "meta" in data:
        state, meta = data["model"], data["meta"]
    else:
        state = data
        meta = {"encoder": "none", "base": state["encoder1.block.0.weight"].shape[0], "tile_size": 256}
    if meta.get("encoder", "none") != "none":
        raise ValueError(f"{path} was trained with the '{meta['encoder']}' encoder. "
                         "This project only supports the standard U-Net.")
    model = UNet(base=meta["base"]).to(device)
    model.load_state_dict(state)
    model.eval()
    model.meta = meta
    return model
