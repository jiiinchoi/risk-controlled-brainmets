"""Training objectives: segmentation anchors and the class-wise conformal risk training (CRT) loss.

Each training batch is [D_cal; D_pred]. For every tumor class c predicted by the network:

    lambda_c(theta) = differentiable CRC threshold on the c-positive slices of D_cal   (get_lambda_theta)
    L_FP,c          = sigmoid surrogate of the voxel FPR of class c on D_pred           (fpr_loss)
    L(theta)        = mean_c L_FP,c + w_anchor * anchor(whole batch)

J-CRT: one softmax network, p_c = softmax(z)_c, mean over NETC, SNFH and ET, anchor = CE + soft Dice.
Independent CRT: one sigmoid network per class, p_c = sigmoid(z), anchor = BCE + soft Dice.

get_lambda_theta and fpr_loss follow the conformal risk training reference implementation of Yeh et al.
(github.com/chrisyeh96/conformal-risk-training).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

CRT_CONFIG = {
    "lr": 1e-4,                # Adam
    "T": 0.01,                 # temperature of the sigmoid FP surrogate
    "alpha": 0.10,             # target FNR inside training, every class
    "num_cal_per_class": 12,   # c-positive slices per class in D_cal
    "num_pred": 16,            # D_pred slices (any slice)
    "steps_per_epoch": 250,
    "epochs": 40,
    "w_anchor": 1.0,
    "label_smoothing": 0.02,
}


def get_lambda_theta(preds_cal: Tensor, masks_cal: Tensor, alpha: float) -> Tensor:
    """Differentiable CRC threshold lambda(theta).

    preds_cal: [n, 1, H, W] class probabilities on the c-positive D_cal slices (not detached).
    masks_cal: [n, 1, H, W] bool positives. Positives are weighted so that each slice sums to 1 (slice FNR).
    Only the index is found without gradient; lambda is the mean score in a 0.5 % window around the
    (n+1)-corrected CRC quantile, so it stays connected to theta.
    """
    num_cal = len(preds_cal)
    flat_preds = preds_cal[masks_cal]
    with torch.no_grad():
        weights = masks_cal / masks_cal.sum(dim=(-2, -1), keepdim=True)
        flat_weights = weights[masks_cal]
        sort_inds = torch.argsort(flat_preds, descending=True)
        cum_weights = flat_weights[sort_inds].cumsum(dim=0)
        nz = torch.nonzero(cum_weights > (1 - alpha) * (num_cal + 1))
        if len(nz) == 0:
            raise RuntimeError(f"no valid calibration index for alpha={alpha} with {num_cal} slices")
        lam_ind = int(nz[0].item())
        half = int(np.ceil(len(flat_preds) / 400))
        lam_inds = range(max(0, lam_ind - half), min(len(flat_preds), lam_ind + half))
    return flat_preds[sort_inds][lam_inds].mean()


def fpr_loss(preds: Tensor, masks: Tensor, lam: Tensor, T: float) -> Tensor:
    """Sigmoid surrogate of the slice-normalised voxel FPR. preds: [n, 1, H, W] probabilities, masks: [n, 1, H, W] bool."""
    n = len(preds)
    with torch.no_grad():
        neg = ~masks
        w = (neg / neg.sum(dim=(-2, -1), keepdim=True))[neg]
    return (torch.sigmoid((preds[neg] - lam) / T) * w).sum() / n


def softmax_anchor(logits: Tensor, target: Tensor, label_smoothing: float, eps: float = 1e-6) -> Tensor:
    """CE (label smoothing) + soft Dice averaged over all K classes, background included.
    Label smoothing keeps the softmax away from saturation; otherwise the FP surrogate has no gradient."""
    ce = F.cross_entropy(logits, target, label_smoothing=label_smoothing)
    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + onehot.sum(dim=(2, 3))
    return ce + (1 - ((2 * inter + eps) / (union + eps)).mean())


def onehot(masks: Tensor, classes: list[int]) -> Tensor:
    return torch.stack([masks == k for k in classes], 1).float()


def sigmoid_anchor(logits: Tensor, target: Tensor, label_smoothing: float, eps: float = 1e-6) -> Tensor:
    """BCE (targets smoothed to [ls, 1 - ls]) + soft Dice averaged over the predicted classes."""
    bce = F.binary_cross_entropy_with_logits(logits, target * (1 - 2 * label_smoothing) + label_smoothing)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(2, 3))
    union = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return bce + 1 - ((2 * inter + eps) / (union + eps)).mean()


class ClasswiseBatchSampler:
    """Indices of [D_cal; D_pred].

    D_cal: for NETC, SNFH and ET in turn, num_cal_per_class slices containing that class, no duplicates in the batch.
    D_pred: num_pred slices from all slices, drawn independently of D_cal.
    The sampler always draws for all three classes, so J-CRT and every Independent CRT network see the same batches.
    """

    def __init__(self, slice_classes: list[set[int]], num_cal_per_class: int, num_pred: int, seed: int,
                 classes: tuple[int, ...] = (1, 2, 3)):
        self.pos = {k: np.array([i for i, s in enumerate(slice_classes) if k in s]) for k in classes}
        self.n_all = len(slice_classes)
        self.k, self.num_pred = num_cal_per_class, num_pred
        self.rng = np.random.default_rng(seed)

    def next(self) -> tuple[np.ndarray, np.ndarray]:
        cal: list[int] = []
        for k in self.pos:
            cand = np.setdiff1d(self.pos[k], cal, assume_unique=True)
            cal.extend(self.rng.choice(cand, self.k, replace=False).tolist())
        pred = self.rng.choice(self.n_all, self.num_pred, replace=False)
        return np.array(cal), pred


def crt_loss(model, images: Tensor, masks: Tensor, n_cal: int, head: str, classes: list[int], alpha: float,
             T: float, w_anchor: float, label_smoothing: float) -> dict:
    """images/masks = [D_cal; D_pred] (first n_cal rows are D_cal), masks hold labels 0..3.

    head = "softmax": 4-output network, p_c = softmax(z)_c (J-CRT, classes = [1, 2, 3]).
    head = "sigmoid": output channel j predicts classes[j] (Independent CRT, classes = [c]).
    One forward pass; returns the loss terms (not yet backpropagated).
    """
    logits = model(images).float()
    if head == "softmax":
        prob, ch = torch.softmax(logits, dim=1), {k: k for k in classes}
        anchor = softmax_anchor(logits, masks, label_smoothing)
    else:
        prob, ch = torch.sigmoid(logits), {k: j for j, k in enumerate(classes)}
        anchor = sigmoid_anchor(logits, onehot(masks, classes), label_smoothing)
    lam, fp = {}, {}
    for k in classes:
        pos_cal = masks[:n_cal] == k
        units = pos_cal.flatten(1).any(1)
        lam[k] = get_lambda_theta(prob[:n_cal, ch[k]][units].unsqueeze(1), pos_cal[units].unsqueeze(1), alpha)
        fp[k] = fpr_loss(prob[n_cal:, ch[k]:ch[k] + 1], (masks[n_cal:] == k).unsqueeze(1), lam=lam[k], T=T)
    fp_mean = torch.stack(list(fp.values())).mean()
    return {"total": fp_mean + w_anchor * anchor, "fp_mean": fp_mean, "anchor": anchor, "lam": lam, "fp": fp}
