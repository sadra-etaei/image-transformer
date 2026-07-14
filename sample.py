"""Generate images from a trained Image Transformer checkpoint.

Usage:
    python sample.py --ckpt checkpoints/best.pt --n-samples 16

Sampling is fully autoregressive: one forward pass per intensity value,
so 32*32*3 = 3072 passes per batch of images. Expect it to be slow.
"""
import argparse
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from src.img_transformer import ImageTransformer


def parse_args():
    p = argparse.ArgumentParser(description="Sample from a trained Image Transformer")
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--out", default="samples/samples.png")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--height", type=int, default=32)
    p.add_argument("--width", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location=device)
    model = ImageTransformer(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.ckpt} (step {ckpt.get('step', '?')}, "
          f"test {ckpt.get('test_bpd', float('nan')):.3f} bits/dim)")

    print(f"sampling {args.n_samples} images at temperature {args.temperature}...")
    t0 = time.time()
    images = model.sample(args.height, args.width, channels=3,
                          batch_size=args.n_samples,
                          temperature=args.temperature, device=device)
    print(f"done in {time.time() - t0:.1f}s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid = images.permute(0, 3, 1, 2).float() / 255.0  # [B, C, H, W] in [0, 1]
    nrow = max(1, int(args.n_samples ** 0.5))
    save_image(grid, out, nrow=nrow)
    print(f"saved grid to {out}")


if __name__ == "__main__":
    main()
