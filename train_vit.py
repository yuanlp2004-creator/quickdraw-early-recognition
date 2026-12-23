"""Visual Transformer controls on exactly the 48x48 CNN prefix task."""
import argparse
import torch
from torch import nn
from torch.nn import functional as F
from train import load_split, train_one
from prepare_data import DATA, sha256, CLASSES


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


class MatchedViT(nn.Module):
    """Budget-matched patch transformer with global average pooling."""
    def __init__(self, width=160, heads=4, depth=4, hidden=400, patch=6):
        super().__init__()
        self.patch = nn.Conv2d(1, width, patch, stride=patch)
        self.pos = nn.Parameter(torch.empty(1, (48 // patch) ** 2, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.Sequential(*(Block(width, heads, hidden) for _ in range(depth)))
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.15),
                                        nn.Linear(width, len(CLASSES)))

    def forward(self, pixels):
        x = self.patch(pixels).flatten(2).transpose(1, 2)
        x = x + self.pos.to(x.dtype)
        return self.classifier(self.blocks(x).mean(dim=1).float())


class TinyViT48(MatchedViT):
    """ViT-Tiny dimensions, smaller patches and average pooling for the sketch task."""
    def __init__(self):
        super().__init__(width=192, heads=3, depth=12, hidden=768, patch=8)


MODELS = {"vit_matched": MatchedViT, "vit_tiny": TinyViT48}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=MODELS, default="vit_matched")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    data = {"train": load_split("scale_train", device),
            "model_val": load_split("scale_model_val", device)}
    assert data["train"]["x"].shape == (80000, 8, 48, 48)
    extra = (dict(warmup_epochs=2, lr=0.0005, lr_min=0.000025) if args.arch == "vit_tiny" else {})
    for seed in args.seeds:
        train_one("prefix", seed, 24, 256, data, device, sha256(DATA / "scale_manifest.json"),
                  architecture=MODELS[args.arch], run_tag=args.arch, prediction_splits=("model_val",),
                  **extra)


if __name__ == "__main__":
    main()
