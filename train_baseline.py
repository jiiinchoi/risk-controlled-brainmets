"""Train a baseline network from scratch.

  softmax  4-class network (background, NETC, SNFH, ET), CE (label smoothing 0.02) + soft Dice.
           Used directly by Post-hoc CRC and as the starting point of J-CRT.
  sigmoid  1-output network for one class (--cls), BCE (label smoothing 0.02) + soft Dice.
           Starting point of Independent CRT.

Adam, batch 16, cosine learning rate 1e-3 -> 1e-6 per step, gradient clipping 1.0, 200 epochs, seed 0.
Checkpoint selection on the validation patients: highest mean pooled Dice over the predicted classes
(argmax for softmax, p >= 0.5 for sigmoid). best.pt and last.pt are written to --out.

  python train_baseline.py --data data/brats --split splits/brats_mets.json --head softmax --out runs/brats/baseline
  python train_baseline.py --data data/brats --split splits/brats_mets.json --head sigmoid --cls NETC \
      --out runs/brats/indep_base_NETC
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from jcrt.data import CHANNELS, CLASSES, SliceDataset, load_split
from jcrt.losses import onehot, sigmoid_anchor, softmax_anchor
from jcrt.model import UNet2D

CFG = {"label_smoothing": 0.02, "lr": 1e-3, "lr_min": 1e-6, "batch_size": 16, "epochs": 200, "grad_clip_norm": 1.0,
       "seed": 0}


@torch.no_grad()
def val_dice(model, ds: SliceDataset, device, head: str, classes: list[int]) -> float:
    model.eval()
    inter = np.zeros(len(classes)); ps = np.zeros(len(classes)); gs = np.zeros(len(classes))
    for s in range(0, len(ds), 64):
        img, msk = ds.get_batch(np.arange(s, min(s + 64, len(ds))))
        z = model(img.to(device)).float(); msk = msk.to(device)
        for j, k in enumerate(classes):
            p = (z.argmax(1) == k) if head == "softmax" else (z[:, j] >= 0)
            g = msk == k
            inter[j] += (p & g).sum().item(); ps[j] += p.sum().item(); gs[j] += g.sum().item()
    return float(np.mean([2 * inter[j] / max(ps[j] + gs[j], 1) for j in range(len(classes))]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of case files (<case_id>.npz)")
    ap.add_argument("--split", required=True, help="split json")
    ap.add_argument("--head", choices=("softmax", "sigmoid"), default="softmax")
    ap.add_argument("--cls", choices=list(CLASSES), help="class of a sigmoid network")
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=CHANNELS,
                    help="input channels, e.g. --channels t1c for the T1c-only ablation")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if (a.head == "sigmoid") != (a.cls is not None):
        ap.error("--cls is required for --head sigmoid and not allowed for softmax")
    classes = [1, 2, 3] if a.head == "softmax" else [CLASSES[a.cls]]
    cfg = dict(CFG, epochs=a.epochs, head=a.head, classes=classes, channels=a.channels)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)

    split = load_split(a.split)
    tr = SliceDataset(a.data, split["train"], tuple(a.channels))
    va = SliceDataset(a.data, split["val"], tuple(a.channels))
    torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(len(a.channels), 4 if a.head == "softmax" else 1).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    spe = len(tr) // cfg["batch_size"]; total = cfg["epochs"] * spe
    lr_at = lambda t: cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * t / total))

    best, step, t0 = -1.0, 0, time.time()
    for ep in range(cfg["epochs"]):
        model.train(); perm = rng.permutation(len(tr)); L = []
        for s in range(spe):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            img, msk = tr.get_batch(perm[s * cfg["batch_size"]:(s + 1) * cfg["batch_size"]])
            img, msk = img.to(dev), msk.to(dev)
            z = model(img).float()
            loss = (softmax_anchor(z, msk, cfg["label_smoothing"]) if a.head == "softmax"
                    else sigmoid_anchor(z, onehot(msk, classes), cfg["label_smoothing"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"]); opt.step()
            L.append(loss.item()); step += 1
        d = val_dice(model, va, dev, a.head, classes)
        print(json.dumps({"epoch": ep, "train_loss": float(np.mean(L)), "val_mean_dice": d,
                          "elapsed_s": round(time.time() - t0)}), flush=True)
        if d > best:
            best = d
            torch.save(model.state_dict(), out / "best.pt")
        torch.save(model.state_dict(), out / "last.pt")


if __name__ == "__main__":
    main()
