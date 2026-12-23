"""Train the original and widened residual CNNs on expanded supervision."""
import argparse

import torch
from torch import nn

from prepare_data import DATA, sha256
from train import SketchCNN, block, load_split, train_one


SCALE_SEEDS = (101, 202, 303)
ARCHITECTURES = {"scale_cnn": SketchCNN}


class ResidualBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride=1):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
        )
        self.shortcut = (nn.Identity() if stride == 1 and channels_in == channels_out else
                         nn.Sequential(nn.Conv2d(channels_in, channels_out, 1,
                                                 stride=stride, bias=False),
                                       nn.BatchNorm2d(channels_out)))
        self.activation = nn.ReLU()

    def forward(self, features):
        return self.activation(self.residual(features) + self.shortcut(features))


class WideSketchCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            *block(1, 32), *block(32, 64),
            ResidualBlock(64, 96, stride=2),
            ResidualBlock(96, 128),
            ResidualBlock(128, 128),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
            nn.Linear(1152, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 10),
        )


ARCHITECTURES["scale_wide"] = WideSketchCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", nargs="+", choices=tuple(ARCHITECTURES),
                        default=tuple(ARCHITECTURES))
    parser.add_argument("--seeds", nargs="+", type=int, default=SCALE_SEEDS)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    data = {"train": load_split("scale_train", device),
            "model_val": load_split("scale_model_val", device)}
    fingerprint = sha256(DATA / "scale_manifest.json")
    for name in args.arch:
        for seed in args.seeds:
            train_one("prefix", seed, args.epochs, args.batch_size, data, device, fingerprint,
                      architecture=ARCHITECTURES[name], run_tag=name,
                      prediction_splits=("model_val",))


if __name__ == "__main__":
    main()
