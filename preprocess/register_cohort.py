"""Bring UCSF-BMSR or UCSD-BMETS cases into the BraTS-METS space -> case files.

template  Mean of the z-scored T1c of 30 BraTS-METS training cases (numpy default_rng(0) draw).
register  Per case: rigid (no scaling) Mattes mutual-information registration of the T1c to the template, moments
          initialisation, 3 levels. All modalities are resampled to the template grid (240 x 240 x 155, 1 mm; linear
          for images, nearest neighbour for the segmentation), masked by the registered T1c brain mask and z-scored
          over their nonzero voxels. Slices with brain are kept.
          Output <out>/<case_id>.npz: img float16 [S, 4, 240, 240], gt uint8 [S, 240, 240], z [S], and the normalised
          cross-correlation with the template (ncc) as a registration check.
The metric uses random sampling, so registration results vary slightly between runs.

  python preprocess/register_cohort.py template --raw <BraTS-METS training folder> --split splits/brats_mets.json \
      --template data/template_t1c.nii.gz
  python preprocess/register_cohort.py register --cases cases_ucsd.csv --template data/template_t1c.nii.gz \
      --out data/ucsd --workers 8
cases.csv columns: case_id,t1n,t1c,t2w,t2f,seg (paths to the NIfTI files of each case).
"""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk

MODS = ("t1n", "t1c", "t2w", "t2f")


def zscore(a: np.ndarray) -> np.ndarray:
    fg = a != 0
    return np.where(fg, (a - a[fg].mean()) / a[fg].std(), 0)


def template(raw: Path, split: Path, out: Path):
    ids = sorted(json.load(open(split))["train"])
    pick = np.random.default_rng(0).choice(ids, 30, replace=False)
    acc = cnt = ref = None
    for cid in pick:
        im = sitk.ReadImage(str(raw / cid / f"{cid}-t1c.nii.gz"), sitk.sitkFloat32)
        a = sitk.GetArrayFromImage(im); m = a != 0
        a[m] = (a[m] - a[m].mean()) / a[m].std()
        acc = a if acc is None else acc + a
        cnt = m.astype(np.int32) if cnt is None else cnt + m
        ref = im
    t = sitk.GetImageFromArray((acc / np.maximum(cnt, 1)).astype(np.float32)); t.CopyInformation(ref)
    out.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(t, str(out))


def rigid(fix, mov):
    mv = sitk.GetImageFromArray(zscore(sitk.GetArrayFromImage(mov).astype(np.float32)).astype(np.float32))
    mv.CopyInformation(mov)
    init = sitk.CenteredTransformInitializer(sitk.BinaryThreshold(fix, -1e-6, 1e-6, 0, 1),
                                             sitk.BinaryThreshold(mv, -1e-6, 1e-6, 0, 1), sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(50); r.SetMetricSamplingStrategy(r.RANDOM); r.SetMetricSamplingPercentage(0.05, 0)
    r.SetInterpolator(sitk.sitkLinear); r.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-3, 150, 0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1]); r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SetInitialTransform(init, inPlace=False)
    return r.Execute(fix, mv)


def register_one(job):
    row, tmpl, out = job
    f = out / f"{row['case_id']}.npz"
    if f.exists():
        return row["case_id"], "exists"
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    fix = sitk.ReadImage(str(tmpl), sitk.sitkFloat32)
    t1c = sitk.ReadImage(row["t1c"], sitk.sitkFloat32)
    T = rigid(fix, t1c)
    res = lambda im, interp: sitk.GetArrayFromImage(sitk.Resample(im, fix, T, interp, 0.0))
    brain = res(sitk.Cast(t1c != 0, sitk.sitkUInt8), sitk.sitkNearestNeighbor) > 0
    vols = []
    for m in MODS:
        a = res(sitk.ReadImage(row[m], sitk.sitkFloat32), sitk.sitkLinear).astype(np.float32)
        a[~brain] = 0
        fg = a != 0
        if fg.any() and a[fg].std() > 1e-6:
            a[fg] = (a[fg] - a[fg].mean()) / a[fg].std()
        vols.append(a)
    seg = res(sitk.ReadImage(row["seg"], sitk.sitkUInt8), sitk.sitkNearestNeighbor).astype(np.uint8)   # [Z, Y, X]
    keep = brain.any((1, 2)); z = np.nonzero(keep)[0]
    # same orientation as the BraTS-METS case files (NIfTI array order x, y per slice)
    img = np.stack(vols, 1)[keep].transpose(0, 1, 3, 2).astype(np.float16)
    gt = seg[keep].transpose(0, 2, 1)
    tm = sitk.GetArrayFromImage(fix)[keep].transpose(0, 2, 1)
    ncc = float(np.corrcoef(tm.ravel(), img[:, 1].ravel())[0, 1])
    np.savez_compressed(f, img=img, gt=gt, z=z, ncc=ncc)
    return row["case_id"], f"ncc={ncc:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("template", "register"))
    ap.add_argument("--template", required=True, help="template path (written by 'template', read by 'register')")
    ap.add_argument("--raw"); ap.add_argument("--split")
    ap.add_argument("--cases"); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.step == "template":
        template(Path(a.raw), Path(a.split), Path(a.template))
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(r, Path(a.template), out) for r in csv.DictReader(open(a.cases))]
    with Pool(a.workers) as p:
        for i, (cid, msg) in enumerate(p.imap_unordered(register_one, jobs)):
            print(f"{i + 1}/{len(jobs)} {cid} {msg}", flush=True)


if __name__ == "__main__":
    main()
