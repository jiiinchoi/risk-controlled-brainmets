"""Case files, patient-level splits and the 2D slice dataset.

Each case is one file <data_dir>/<case_id>.npz, written by preprocess/:
    img  float16 [S, 4, 240, 240]  axial slices that contain brain; channels t1n, t1c, t2w, t2f, z-scored in the brain
    gt   uint8   [S, 240, 240]     0 background, 1 NETC, 2 SNFH, 3 ET
    z    int     [S]               axial index of each slice in the 240 x 240 x 155 volume

Any other label (resection cavity, 4) is set to background.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

CHANNELS = ("t1n", "t1c", "t2w", "t2f")
CLASSES = {"NETC": 1, "SNFH": 2, "ET": 3}
ROLES = ("train", "val", "calib", "test")


def load_split(path: str | Path) -> dict[str, list[str]]:
    """Patient-level split {role: [case ids]}. The order of each list is kept: evaluation resplits depend on it."""
    s = json.load(open(path))
    seen: set[str] = set()
    for r in ROLES:
        if seen & set(s[r]):
            raise ValueError(f"{path}: cases in more than one role: {sorted(seen & set(s[r]))}")
        seen |= set(s[r])
    return {r: list(s[r]) for r in ROLES}


def load_case(data_dir: str | Path, case_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(Path(data_dir) / f"{case_id}.npz")
    gt = d["gt"]
    return d["img"], np.where(gt > 3, 0, gt).astype(np.uint8), d["z"]


class SliceDataset:
    """All slices of the given cases, held in memory (float16), in case order and slice order."""

    def __init__(self, data_dir: str | Path, case_ids: list[str], channels: tuple[str, ...] = CHANNELS):
        self.ch = [CHANNELS.index(c) for c in channels]
        sizes = [len(np.load(Path(data_dir) / f"{c}.npz")["z"]) for c in case_ids]
        n = int(sum(sizes))
        self.images = np.empty((n, len(self.ch), 240, 240), np.float16)
        self.masks = np.empty((n, 240, 240), np.uint8)
        self.ranges: dict[str, range] = {}
        start = 0
        for cid, s in zip(case_ids, sizes):
            img, gt, _ = load_case(data_dir, cid)
            self.images[start:start + s] = img[:, self.ch]
            self.masks[start:start + s] = gt
            self.ranges[cid] = range(start, start + s)
            start += s

    def __len__(self) -> int:
        return len(self.masks)

    def get_batch(self, idxs) -> tuple[torch.Tensor, torch.Tensor]:
        idxs = np.asarray(idxs)  # order kept: the first rows of a CRT batch are D_cal
        return (torch.from_numpy(self.images[idxs].astype(np.float32)),
                torch.from_numpy(self.masks[idxs].astype(np.int64)))

    def patient_slices(self) -> dict[str, range]:
        return self.ranges

    def slice_classes(self) -> list[set[int]]:
        return [set(np.unique(m).tolist()) - {0} for m in self.masks]
