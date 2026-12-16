# Risk-controlled brain metastasis segmentation with joint conformal risk training

Code for the paper **"Risk-Controlled Brain Metastasis Segmentation with Joint Conformal Risk Training Across Multiple MRI Cohorts"** (MDPI *Diagnostics*, under review).

Class-wise conformal risk control (CRC) bounds the expected false-negative rate (FNR) of each tumor sub-region (NETC, SNFH, ET) on held-out patients. Applied after training, it often needs very low thresholds and produces large false-positive (FP) volumes. **J-CRT** (joint conformal risk training) fine-tunes one softmax network through a differentiable CRC threshold for every class, so that the thresholds calibrated afterwards give less FP volume at the same FNR target. The paper compares J-CRT with post-hoc CRC and with Independent CRT (one sigmoid network trained per class) on three brain metastasis MRI cohorts.

## Repository layout

```
jcrt/
  model.py        2D U-Net
  data.py         case files, patient-level splits, slice dataset
  losses.py       differentiable CRC threshold, FP surrogate, anchors, CRT loss, batch sampler
  crc.py          class-wise patient-level CRC
  lesions.py      lesion-wise sensitivity, IoU >= 0.5, lesion-wise Dice, FP volume
preprocess/
  prepare_brats.py     BraTS-METS NIfTI -> case files
  register_cohort.py   UCSF-BMSR / UCSD-BMETS: rigid registration to a BraTS-METS T1c template -> case files
splits/           patient-level splits used in the paper
train_baseline.py softmax baseline (Post-hoc CRC, start of J-CRT) and per-class sigmoid baselines (start of Independent CRT)
train_crt.py      J-CRT and Independent CRT
evaluate.py       CRC and FP-budget thresholds over 1,000 calibration/evaluation resplits, all metrics of the paper
```

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.5 (CUDA 12.1), NumPy 2.2, SciPy 1.15, pandas 2.3, nibabel 5.4 and SimpleITK 2.5 on one GPU.

## Data

The data are not included. All cohorts are public:

| Cohort | Source | Patients |
|---|---|---|
| BraTS-METS | BraTS-METS 2025 training data, non-UCSF institutions | 328 |
| UCSF-BMSR | UCSF cases of the BraTS-METS 2025 training data, pre-treatment examination | 221 |
| UCSD-BMETS | UCSD-BMETS-Longitudinal, The Cancer Imaging Archive ([doi:10.7937/5EJB-9G94](https://doi.org/10.7937/5EJB-9G94)), first examination with metastases before resection or radiotherapy | 241 |

Labels: 1 = NETC, 2 = SNFH, 3 = ET; resection cavity (4) is set to background. `splits/*.json` list the case ids of the train / val / calib / test patients (70 % train + val, 15 % calibration, 15 % test). Keep the list order: the evaluation resplits depend on it.

All code reads one file per case, `<case_id>.npz`, holding `img` (float16 `[S, 4, 240, 240]`, channels t1n, t1c, t2w, t2f, z-scored inside the brain), `gt` (uint8 `[S, 240, 240]`) and `z` (axial index of each slice). Only slices that contain brain are stored.

```bash
# BraTS-METS (already 1 mm isotropic in a common space)
python preprocess/prepare_brats.py --raw <BraTS-METS training folder> --split splits/brats_mets.json --out data/brats

# UCSF-BMSR and UCSD-BMETS: template from 30 BraTS-METS training cases, then rigid registration of every case
python preprocess/register_cohort.py template --raw <BraTS-METS training folder> --split splits/brats_mets.json \
    --template data/template_t1c.nii.gz
python preprocess/register_cohort.py register --cases cases_ucsd.csv --template data/template_t1c.nii.gz --out data/ucsd
```

`cases_*.csv` has the columns `case_id,t1n,t1c,t2w,t2f,seg` (paths of each case's NIfTI files), with the case ids of the split file.

## Training

Each cohort is trained separately. For BraTS-METS (replace data and split for the other cohorts):

```bash
D="--data data/brats --split splits/brats_mets.json"

# Post-hoc CRC baseline, also the starting point of J-CRT
python train_baseline.py $D --head softmax --out runs/brats/baseline

# J-CRT, seeds 0-2
for s in 0 1 2; do
  python train_crt.py --method jcrt $D --base-ckpt runs/brats/baseline/best.pt --seed $s --out runs/brats/jcrt_s$s
done

# Independent CRT: one sigmoid baseline per class, then CRT per class, seeds 0-2
for c in NETC SNFH ET; do
  python train_baseline.py $D --head sigmoid --cls $c --out runs/brats/indep_base_$c
  for s in 0 1 2; do
    python train_crt.py --method indep --cls $c $D --base-ckpt runs/brats/indep_base_$c/best.pt --seed $s \
        --out runs/brats/indep_${c}_s$s
  done
done
```

Settings: baselines use Adam with a cosine learning rate from 1e-3 to 1e-6, batch 16, 200 epochs. CRT uses Adam 1e-4, 40 epochs × 250 steps, 12 class-positive slices per class in D_cal plus 16 slices in D_pred, α = 0.1 and temperature 0.01. Checkpoints are selected on the validation patients only.

**T1c-only ablation:** add `--channels t1c` to every training and evaluation command.

## Evaluation

List the checkpoints of each method in a `models.json` (see the docstring of `evaluate.py`), then run:

```bash
E="--out eval/brats"
python evaluate.py export $E --data data/brats --split splits/brats_mets.json --models models_brats.json
python evaluate.py thresholds $E
python evaluate.py records $E --workers 8
python evaluate.py summary $E
```

- **Pool and resplits:** the calibration and test patients form the pool. Each of the 1,000 resplits (numpy `default_rng(0)`) calibrates on one half and evaluates on the other. Split `fixed` is the original calibration/test split. Seeds of a method are averaged within each resplit.
- **Operating points:**
  - Class-wise CRC at α = 0.05 to 0.30, with the strict (N+1) rule on the float16 score grid. When α ≤ 1/(N+1), the threshold is 0.
  - Matched FP budgets of 2, 5, 10 and 50 mL, applied to max(p_ET, p_NETC). This has no FNR guarantee.
- **Metrics:** class-wise voxel FNR and FPR; FP volume outside the reference tumor core; any-overlap and IoU ≥ 0.5 lesion-wise sensitivity; lesion-wise Dice. Each lesion metric is given for all lesions and for lesions < 5 mm. Definitions are in `jcrt/lesions.py`.
- **Outputs:** `per_split.csv`, `summary.csv` (mean, SD, 2.5 and 97.5 percentiles over resplits), `paired_diff.csv` (J-CRT minus each other method) and `calib_size.csv` (calibration-set size).

**Cross-cohort transfer:** evaluate the BraTS-METS models on the whole target cohort. Recalibration uses resplits of the target cohort into halves. Direct transfer (split `direct`) uses the thresholds of the 49 BraTS-METS calibration patients.

```bash
python evaluate.py export --out eval/ucsd_transfer --data data/ucsd --split splits/ucsd_bmets.json \
    --models models_brats.json --pool all
python evaluate.py thresholds --out eval/ucsd_transfer --transfer-from eval/brats
python evaluate.py records --out eval/ucsd_transfer
python evaluate.py summary --out eval/ucsd_transfer
```

`export` stores the scores of every model on every pool patient as float16, about 50 MB per patient and model. `records` is the slow step. It runs in parallel over patients with `--workers`, and `--n-splits` and `--alphas` on `thresholds` reduce its work.

## Notes

- The guarantee is marginal: it bounds the mean per-patient voxel FNR of each class, given exchangeable calibration and test patients within a cohort. It does not hold for direct cross-cohort transfer or for the matched-FP-budget operating points.
- J-CRT is trained at a single risk level (α = 0.1). Other levels only change the calibration.
- `get_lambda_theta` and `fpr_loss` follow the conformal risk training reference implementation of Yeh et al. ([chrisyeh96/conformal-risk-training](https://github.com/chrisyeh96/conformal-risk-training)).

## Citation

```bibtex
@article{jcrt_brainmets,
  title   = {Risk-Controlled Brain Metastasis Segmentation with Joint Conformal Risk Training Across Multiple MRI Cohorts},
  author  = {...},
  journal = {Diagnostics},
  year    = {2026},
  note    = {under review}
}
```

## License

MIT (see `LICENSE`).
