"""Conformal risk training from a trained baseline.

  --method jcrt   J-CRT: the 4-class softmax baseline is fine-tuned with the mean of the NETC, SNFH and ET FP losses.
  --method indep  Independent CRT: the 1-output sigmoid baseline of class --cls is fine-tuned with its own FP loss.

Adam 1e-4, 40 epochs x 250 steps, no early stopping; each step uses 12 c-positive slices per class as D_cal and
16 slices as D_pred (jcrt/losses.py), alpha = 0.10 for every class. After every epoch each class is calibrated with
patient-level CRC at alpha on the validation patients; the epoch with the lowest mean (over the network's classes)
patient-mean voxel FPR is saved as best.pt. Calibration and test patients are never loaded.

  python train_crt.py --method jcrt --data data/brats --split splits/brats_mets.json \
      --base-ckpt runs/brats/baseline/best.pt --seed 0 --out runs/brats/jcrt_s0
  python train_crt.py --method indep --cls NETC --data data/brats --split splits/brats_mets.json \
      --base-ckpt runs/brats/indep_base_NETC/best.pt --seed 0 --out runs/brats/indep_NETC_s0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from jcrt.crc import predict_bits, validation_fpr
from jcrt.data import CHANNELS, CLASSES, SliceDataset, load_split
from jcrt.losses import CRT_CONFIG, ClasswiseBatchSampler, crt_loss
from jcrt.model import UNet2D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=("jcrt", "indep"), required=True)
    ap.add_argument("--cls", choices=list(CLASSES), help="class of an Independent CRT network")
    ap.add_argument("--data", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--base-ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="batch order and torch seed")
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=CHANNELS)
    for k, v in CRT_CONFIG.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    if (a.method == "indep") != (a.cls is not None):
        ap.error("--cls is required for --method indep and not allowed for jcrt")
    head = "softmax" if a.method == "jcrt" else "sigmoid"
    classes = [1, 2, 3] if a.method == "jcrt" else [CLASSES[a.cls]]
    cfg = {k: getattr(a, k) for k in CRT_CONFIG}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({**cfg, "method": a.method, "classes": classes, "seed": a.seed, "channels": a.channels,
               "base_ckpt": a.base_ckpt}, open(out / "config.json", "w"), indent=1)

    split = load_split(a.split)
    tr = SliceDataset(a.data, split["train"], tuple(a.channels))
    va = SliceDataset(a.data, split["val"], tuple(a.channels))
    sampler = ClasswiseBatchSampler(tr.slice_classes(), cfg["num_cal_per_class"], cfg["num_pred"], a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(len(a.channels), 4 if head == "softmax" else 1)
    model.load_state_dict(torch.load(a.base_ckpt, map_location="cpu", weights_only=True))
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    best, t0 = float("inf"), time.time()
    for ep in range(cfg["epochs"]):
        model.train(); L = []
        for _ in range(cfg["steps_per_epoch"]):
            cal_idx, pred_idx = sampler.next()
            img, msk = tr.get_batch(np.concatenate([cal_idx, pred_idx]))
            r = crt_loss(model, img.to(dev), msk.to(dev), len(cal_idx), head, classes, cfg["alpha"], cfg["T"],
                         cfg["w_anchor"], cfg["label_smoothing"])
            if not torch.isfinite(r["total"]):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(); r["total"].backward(); opt.step()
            L.append(r["total"].item())
        fpr = validation_fpr(predict_bits(model, va, dev, head, classes), va, classes, cfg["alpha"])
        if fpr is None:
            raise RuntimeError(f"validation CRC infeasible at alpha={cfg['alpha']}; checkpoint selection undefined")
        print(json.dumps({"epoch": ep, "train_loss": float(np.mean(L)), "val_mean_fpr": fpr,
                          "elapsed_s": round(time.time() - t0)}), flush=True)
        if fpr < best:
            best = fpr
            torch.save(model.state_dict(), out / "best.pt")
        torch.save(model.state_dict(), out / "last.pt")


if __name__ == "__main__":
    main()
