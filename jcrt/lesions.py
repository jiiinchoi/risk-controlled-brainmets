"""Lesion-level metrics on the tumor core (TC = NETC | ET), 1 mm isotropic volumes.

GT lesion       3D 26-connected component of the TC.
Prediction      (p_ET >= lam_ET) | (p_NETC >= lam_NETC), restricted to the brain (any modality nonzero).
Size bin        equivalent-sphere diameter: < 5, 5-10, 10-20, >= 20 mm.
Any-overlap     the lesion overlaps the prediction in >= 1 voxel.
IoU >= 0.5      some predicted component has IoU >= 0.5 with the lesion.
Lesion Dice     predicted components touching the lesion (26-neighbourhood) are matched to it;
                Dice = 2 |lesion in matched| / (|matched| + |lesion|), 0 if nothing touches it.
FP volume       predicted voxels outside the GT TC, in mL.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ni

ST = np.ones((3, 3, 3), bool)
EDGES = np.array([5.0, 10.0, 20.0])
NBIN = 4  # < 5, 5-10, 10-20, >= 20 mm


class CaseLesions:
    """GT lesions of one case, cropped to the bounding box of brain | GT (+2 voxels)."""

    def __init__(self, gt: np.ndarray, brain: np.ndarray):
        u = brain | (gt > 0)
        self.bb = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in ni.find_objects(u.astype(np.uint8))[0])
        gt, self.brain = gt[self.bb], brain[self.bb]
        self.labels, self.n = ni.label((gt == 1) | (gt == 3), ST)
        self.size = np.bincount(self.labels.ravel(), minlength=self.n + 1)[1:].astype(float)
        self.bins = np.digitize((6 * self.size / np.pi) ** (1 / 3), EDGES)
        self.near = []   # per lesion: voxels of the dilated lesion and of the lesion itself
        for i, sl in enumerate(ni.find_objects(self.labels)):
            sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
            m = self.labels[sl] == i + 1
            off = np.array([s.start for s in sl])
            self.near.append((np.argwhere(ni.binary_dilation(m, ST)) + off, np.argwhere(m) + off))

    def metrics(self, pred: np.ndarray) -> dict:
        """pred: bool mask on the cropped grid (use crop()). Returns per-bin counts, FP volume and lesion Dice."""
        pred = pred & self.brain
        L, n, sz = self.labels, self.n, self.size
        lab, n_pred = ni.label(pred, ST)
        psz = np.bincount(lab.ravel(), minlength=n_pred + 1)
        hit = np.bincount(L[pred], minlength=n + 1)[1:] > 0
        both = (L > 0) & (lab > 0)
        iou5 = np.zeros(n, bool)
        if both.any():
            pair, cnt = np.unique(np.stack([L[both], lab[both]], 1), axis=0, return_counts=True)
            iou = cnt / (psz[pair[:, 1]] + sz[pair[:, 0] - 1] - cnt)
            iou5[pair[iou >= 0.5, 0] - 1] = True
        dice = np.zeros(n)
        for i, (dil, vox) in enumerate(self.near):
            mc = np.unique(lab[tuple(dil.T)])
            mc = mc[mc > 0]
            if len(mc):
                ov = np.isin(lab[tuple(vox.T)], mc).sum()
                dice[i] = 2 * ov / (psz[mc].sum() + sz[i])
        count = lambda m: np.bincount(self.bins[m], minlength=NBIN)
        return {"n": count(np.ones(n, bool)), "any": count(hit), "iou5": count(iou5),
                "fp_ml": (pred & (L == 0)).sum() / 1e3, "dice": dice, "bins": self.bins}

    def crop(self, vol: np.ndarray) -> np.ndarray:
        return vol[self.bb]
