"""Experiments. Run from the repository root.

  python run.py dense  --seed 0              # 12 dense widths, 20% noise
  python run.py dense  --seed 0 --noise 0    # same, clean labels
  python run.py imp    --seed 0              # pruning with rewind
  python run.py random --seed 0              # control (needs imp first)
Finished runs are skipped, so rerunning the same command resumes.
"""
import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn as nn

from src.data import get_dataloaders
from src.models import FiveLayerCNN
from src.train import apply_masks, evaluate, train_one_epoch
from src.utils import set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDTHS = [1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64]
FIELDS = ["experiment", "width", "seed", "round", "n_weights", "epoch",
          "train_loss", "train_error", "test_loss", "test_error"]


class GPULoader:
    """Keeps the whole dataset on the device: much faster than a DataLoader."""

    def __init__(self, loader, shuffle_seed=None, batch_size=128):
        self.x, self.y = (t.to(DEVICE) for t in loader.dataset.tensors)
        self.batch_size = batch_size
        self.gen = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)

    def __iter__(self):
        n = len(self.y)
        order = torch.arange(n) if self.gen is None else torch.randperm(n, generator=self.gen)
        for idx in order.to(DEVICE).split(self.batch_size):
            yield self.x[idx], self.y[idx]


def prunable(model):
    """Weights of Conv and Linear layers, by parameter name."""
    return {f"{name}.weight": m.weight for name, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))}


def next_mask(weights, masks, fraction=0.2):
    """Remove the smallest `fraction` of the surviving weights, all layers ranked together."""
    flat_mask = torch.cat([masks[k].flatten() for k in masks])
    flat_abs = torch.cat([weights[k].abs().flatten() for k in masks])
    alive = flat_mask.nonzero().squeeze(1)
    n_remove = round(fraction * len(alive))
    drop = alive[flat_abs[alive].argsort()[:n_remove]]
    flat_mask = flat_mask.clone()
    flat_mask[drop] = 0
    parts = flat_mask.split([masks[k].numel() for k in masks])
    return {k: p.view_as(masks[k]) for k, p in zip(masks, parts)}


def fit(model, masks, path, meta, args):
    """Train one network and write its CSV (only once the run is complete)."""
    train, train_eval, test = get_dataloaders(noise=args.noise)
    train = GPULoader(train, shuffle_seed=args.seed)
    train_eval, test = GPULoader(train_eval), GPULoader(test)
    model.to(DEVICE)
    if masks is not None:
        apply_masks(model, masks)
        n_weights = int(sum(m.sum().item() for m in masks.values()))
    else:
        n_weights = sum(w.numel() for w in prunable(model).values())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    rows = []
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train, opt, loss_fn, DEVICE, masks=masks)
        if epoch % 5 == 0 or epoch == args.epochs:
            tr_err, tr_loss = evaluate(model, train_eval, loss_fn, DEVICE)
            te_err, te_loss = evaluate(model, test, loss_fn, DEVICE)
            rows.append({**meta, "n_weights": n_weights, "epoch": epoch,
                         "train_loss": tr_loss, "train_error": tr_err,
                         "test_loss": te_loss, "test_error": te_err})
            print(f"{path.stem} epoch {epoch}/{args.epochs} train_err={tr_err:.4f} test_err={te_err:.4f}", flush=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f"{path.name}: weights={n_weights} train_err={rows[-1]['train_error']:.4f} "
          f"test_err={rows[-1]['test_error']:.4f}", flush=True)


def run_dense(args):
    name = "dense" if args.noise > 0 else "dense_clean"
    for k in args.widths:
        path = args.out / f"{name}_w{k:02d}_s{args.seed}.csv"
        if path.exists():
            continue
        set_seed(args.seed)
        meta = {"experiment": name, "width": k, "seed": args.seed, "round": 0}
        fit(FiveLayerCNN(k), None, path, meta, args)


def run_pruning(args):
    """mode imp: prune, rewind to the initial weights, retrain.
    mode random: same masks, new random initial weights."""
    ckpt = args.out / f"ckpt_s{args.seed}"
    ckpt.mkdir(parents=True, exist_ok=True)
    init_file = ckpt / "init.pt"
    if not init_file.exists():
        if args.mode == "random":
            raise SystemExit("Run `imp` first: its masks are needed.")
        set_seed(args.seed)
        torch.save(FiveLayerCNN(args.width).state_dict(), init_file)

    for r in range(args.rounds + 1):
        path = args.out / f"{args.mode}_r{r:02d}_s{args.seed}.csv"
        state_file = ckpt / f"round{r:02d}.pt"
        if path.exists() and (args.mode == "random" or state_file.exists()):
            continue
        meta = {"experiment": args.mode, "width": args.width, "seed": args.seed, "round": r}

        if args.mode == "imp":
            set_seed(args.seed)
            model = FiveLayerCNN(args.width)
            model.load_state_dict(torch.load(init_file, map_location="cpu"))  # rewind
            if r == 0:
                masks = {k: torch.ones_like(w) for k, w in prunable(model).items()}
            else:
                prev = torch.load(ckpt / f"round{r-1:02d}.pt", map_location="cpu")
                masks = next_mask(prev["weights"], prev["masks"])
        else:
            if r == 0:
                continue  # dense network, nothing to compare
            if not state_file.exists():
                break
            set_seed(100 + args.seed)
            model = FiveLayerCNN(args.width)
            masks = torch.load(state_file, map_location="cpu")["masks"]

        masks = {k: m.to(DEVICE) for k, m in masks.items()}
        fit(model, masks, path, meta, args)
        if args.mode == "imp":
            weights = {k: w.detach().cpu() for k, w in prunable(model).items()}
            torch.save({"weights": weights, "masks": {k: m.cpu() for k, m in masks.items()}},
                       state_file)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dense", "imp", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    p.add_argument("--width", type=int, default=64, help="starting width for pruning")
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    run_dense(args) if args.mode == "dense" else run_pruning(args)


if __name__ == "__main__":
    main()
