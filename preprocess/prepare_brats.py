"""BraTS-METS cases (already skull-stripped, 1 mm isotropic, 240 x 240 x 155 in a common atlas space) -> case files.

Per case: each modality is z-scored over its nonzero voxels; slices whose T1c contains brain (nonzero) are kept.
Output <out>/<case_id>.npz with img float16 [S, 4, 240, 240] (t1n, t1c, t2w, t2f), gt uint8 [S, 240, 240], z [S].
Arrays are indexed as the NIfTI data array: slice z is volume[:, :, z].

  python preprocess/prepare_brats.py --raw <BraTS-METS training folder> --split splits/brats_mets.json --out data/brats
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

MODS = ("t1n", "t1c", "t2w", "t2f")


def prepare(case_dir: Path, case_id: str) -> dict:
    vols = []
    for m in MODS:
        a = np.asarray(nib.load(str(case_dir / f"{case_id}-{m}.nii.gz")).dataobj, dtype=np.float32)
        if m == "t1c":
            z = np.nonzero((a != 0).any((0, 1)))[0]                            # slices with T1c brain voxels
        fg = a != 0
        if fg.any():
            mean, std = a[fg].mean(), a[fg].std()
            if std > 1e-6:
                a[fg] = (a[fg] - mean) / std
        vols.append(a)
    img = np.stack(vols, 0)                                                    # [4, H, W, D]
    seg = np.rint(np.asarray(nib.load(str(case_dir / f"{case_id}-seg.nii.gz")).dataobj)).astype(np.uint8)
    return {"img": img[..., z].transpose(3, 0, 1, 2).astype(np.float16), "gt": seg[..., z].transpose(2, 0, 1), "z": z}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder with one sub-folder per case (<case_id>/<case_id>-t1c.nii.gz ...)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = [c for r in json.load(open(a.split)).values() if isinstance(r, list) for c in r]
    for i, cid in enumerate(cases):
        f = out / f"{cid}.npz"
        if not f.exists():
            np.savez_compressed(f, **prepare(Path(a.raw) / cid, cid))
        print(f"{i + 1}/{len(cases)} {cid}", flush=True)


if __name__ == "__main__":
    main()
