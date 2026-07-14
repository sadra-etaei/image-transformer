"""Train the Image Transformer on CIFAR-10 (unconditional generation).

Usage:
    python train.py                          # paper-ish defaults
    python train.py --epochs 10 --batch-size 8 --n-layers 4

Reports loss in bits/dim, the metric used in the paper (their best
CIFAR-10 result is 2.90 bits/dim).
"""
import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.img_transformer import ImageTransformer


def parse_args():
    p = argparse.ArgumentParser(description="Train Image Transformer on CIFAR-10")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--warmup-steps", type=int, default=4000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    # model config (paper's CIFAR-10 setup: 12 layers, d=512, ff=2048,
    # 8 heads, dropout 0.3)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--query-shape", type=int, nargs=2, default=(8, 32))
    p.add_argument("--memory-pad", type=int, nargs=2, default=(8, 8))
    p.add_argument("--dropout", type=float, default=0.3)
    return p.parse_args()


def make_loaders(args):
    # PILToTensor keeps raw uint8 intensities; the model wants [H, W, C] longs
    to_hwc = transforms.Compose([
        transforms.PILToTensor(),
        transforms.Lambda(lambda t: t.permute(1, 2, 0).long()),
    ])
    train_set = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=to_hwc)
    test_set = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=to_hwc)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    return train_loader, test_loader


def noam_lr(step, d_model, warmup):
    # LR schedule from "Attention Is All You Need", also used here
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def bits_per_dim(nll_nats):
    return nll_nats / math.log(2)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_nll, total_positions = 0.0, 0
    for images, _ in loader:
        images = images.to(device)
        logits = model(images)
        targets = images.reshape(images.size(0), -1)
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              targets.reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_positions += targets.numel()
    model.train()
    return bits_per_dim(total_nll / total_positions)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    config = dict(d_model=args.d_model, d_ff=args.d_ff, n_heads=args.n_heads,
                  n_layers=args.n_layers, query_shape=tuple(args.query_shape),
                  memory_pad=tuple(args.memory_pad), dropout_rate=args.dropout,
                  max_rows=32, max_cols_channels=32 * 3)
    model = ImageTransformer(**config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.1f}M")

    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        print(f"resumed from {args.resume} at step {step}")

    train_loader, test_loader = make_loaders(args)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_bpd = float("inf")
    model.train()
    for epoch in range(1, args.epochs + 1):
        running_nll, running_positions, t0 = 0.0, 0, time.time()
        for images, _ in train_loader:
            step += 1
            images = images.to(device, non_blocking=True)

            lr = noam_lr(step, args.d_model, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            logits = model(images)
            targets = images.reshape(images.size(0), -1)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            running_nll += loss.item() * targets.numel()
            running_positions += targets.numel()
            if step % args.log_every == 0:
                bpd = bits_per_dim(running_nll / running_positions)
                rate = args.log_every * args.batch_size / (time.time() - t0)
                print(f"epoch {epoch} step {step} | {bpd:.3f} bits/dim | "
                      f"lr {lr:.2e} | {rate:.1f} img/s")
                running_nll, running_positions, t0 = 0.0, 0, time.time()

        test_bpd = evaluate(model, test_loader, device)
        print(f"epoch {epoch} done | test {test_bpd:.3f} bits/dim")

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "config": config, "test_bpd": test_bpd}
        torch.save(ckpt, ckpt_dir / "last.pt")
        if test_bpd < best_bpd:
            best_bpd = test_bpd
            torch.save(ckpt, ckpt_dir / "best.pt")
            print(f"saved new best ({best_bpd:.3f} bits/dim)")


if __name__ == "__main__":
    main()
