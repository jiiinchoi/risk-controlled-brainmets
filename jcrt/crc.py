"""Class-wise patient-level conformal risk control (CRC).

For every tumor class c separately:
    units      = calibration patients with >= 1 ground-truth voxel of class c  (N_c of them)
    L_c,i(lam) = |{v in Y_c,i : p_c(v) < lam}| / |Y_c,i|                       (patient voxel FNR)
    lam_hat_c  = max{lam : (N_c * R_hat_c(lam) + 1) / (N_c + 1) < alpha}
Guarantee (calibration and test patients exchangeable): E[L_c | c present] <= alpha for each class.
Mask: Y_hat_c = 1[p_c >= lam_hat_c].

Scores are stored as float16. For p in [0, 1] the float16 bit pattern (uint16) is monotone in p, so each patient is
summarised by histograms over the 15,361 bit patterns of [0, 1]; a threshold is a bin index b and the mask is
bits(p_c) >= b. lam_hat_c is the largest bin that holds a positive score and meets the rule, which is the same
threshold as a search over the positive scores themselves. If alpha <= 1 / (N_c + 1) no threshold meets the rule.
"""

from __future__ import annotations

import numpy as np
import torch

NBINS = 15361  # uint16 bit patterns of float16 values 0 ... 1.0 (0x3C00)


def to_bits(prob: torch.Tensor) -> np.ndarray:
    """float probabilities -> uint16 bit patterns of their float16 values."""
    return prob.half().cpu().numpy().view(np.uint16)


def histograms(bits: np.ndarray, gt: np.ndarray, classes: list[int] = (1, 2, 3)) -> tuple[np.ndarray, np.ndarray]:
    """bits [S, len(classes), H, W] uint16, gt [S, H, W] -> positive / negative counts [len(classes), NBINS]."""
    pos = np.zeros((len(classes), NBINS), np.int64)
    neg = np.zeros_like(pos)
    for j, k in enumerate(classes):
        m = gt == k
        b = bits[:, j]
        if b.max(initial=0) >= NBINS:
            raise ValueError("score above 1.0")
        pos[j] = np.bincount(b[m], minlength=NBINS)
        neg[j] = np.bincount(b[~m], minlength=NBINS)
    return pos, neg


class RiskTable:
    """Per patient and class, FNR and FPR at every threshold bin. pos, neg: [P, K, NBINS] counts."""

    def __init__(self, pos: np.ndarray, neg: np.ndarray):
        zero = np.zeros(pos.shape[:2] + (1,), np.int64)
        pos_below = np.concatenate([zero, np.cumsum(pos, -1)[..., :-1]], -1)   # positives with bits < b
        neg_below = np.concatenate([zero, np.cumsum(neg, -1)[..., :-1]], -1)
        self.npos, nneg = pos.sum(-1), neg.sum(-1)
        self.haspos = pos > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            self.fnr = pos_below / self.npos[..., None]
            self.fpr = (nneg[..., None] - neg_below) / nneg[..., None]

    def threshold(self, ids: np.ndarray, k: int, alpha: float) -> int | None:
        """CRC threshold bin for class index k from calibration patients ids; None if alpha is infeasible."""
        ids = np.asarray(ids)
        ids = ids[self.npos[ids, k] > 0]
        n = len(ids)
        if n == 0 or alpha <= 1 / (n + 1):
            return None
        risk = self.fnr[ids, k].mean(0)
        ok = np.nonzero(((n * risk + 1) / (n + 1) < alpha) & self.haspos[ids, k].any(0))[0]
        return int(ok.max())


@torch.no_grad()
def predict_bits(model, dataset, device, head: str, classes: list[int], batch_size: int = 64) -> dict[str, np.ndarray]:
    """case id -> uint16 bits [S, 3, H, W] of p_NETC, p_SNFH, p_ET. Classes a sigmoid network does not predict stay 0."""
    model.eval()
    out = {}
    for cid, rows in dataset.patient_slices().items():
        rows = np.asarray(rows)
        parts = []
        for s in range(0, len(rows), batch_size):
            img, _ = dataset.get_batch(rows[s:s + batch_size])
            z = model(img.to(device)).float()
            if head == "softmax":
                p = torch.softmax(z, 1)[:, 1:]
            else:
                p = torch.zeros((z.shape[0], 3) + z.shape[2:], device=device)
                for j, k in enumerate(classes):
                    p[:, k - 1] = torch.sigmoid(z[:, j])
            parts.append(to_bits(p))
        out[cid] = np.concatenate(parts)
    return out


def validation_fpr(bits: dict[str, np.ndarray], dataset, classes: list[int], alpha: float) -> float | None:
    """Checkpoint selection: CRC on the validation patients at alpha for each class, then the mean over classes of
    the patient-mean voxel FPR at those thresholds. None if alpha is infeasible for some class."""
    cids = list(bits)
    pos, neg = zip(*(histograms(bits[c], dataset.masks[np.asarray(dataset.patient_slices()[c])]) for c in cids))
    tab = RiskTable(np.stack(pos), np.stack(neg))
    ids = np.arange(len(cids))
    fpr = []
    for k in classes:
        b = tab.threshold(ids, k - 1, alpha)
        if b is None:
            return None
        fpr.append(tab.fpr[ids, k - 1, b].mean())
    return float(np.mean(fpr))
