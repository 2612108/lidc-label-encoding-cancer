# Handling indeterminate radiologist ratings when training lung nodule classifiers

Code, protocol and aggregate results for the manuscript "Handling indeterminate radiologist ratings when training lung nodule classifiers on frozen computed tomography foundation-model features".

**Question.** For linear heads on frozen CT foundation-model features (FMCIB, CT-FM), do the encoding of the LIDC-IDRI malignancy ratings and the read-out of multi-output heads change the AUC for cancer?

**Short answer.** Excluding, merging, three-class and smoothed labels gave AUCs within 0.03 of each other. Soft, distribution and ordinal targets, and the read-out, could lower the AUC. In the external cohort, neither model outperformed nodule diameter alone.

## Contents

- `protocol/PROTOCOL.md`: the protocol and Amendment V2-1. `protocol/HISTORY.md`: dates and checksums of the original versions.
- `src/common.py`: data loading, the seven encodings, losses, scores, bootstrap and calibration.
- `src/extract_features.py` -> `src/train_heads.py` -> `src/analyze.py`: the three steps, in this order. `src/readout.py` holds the read-out functions.
- `results_v2/`: results of the protocol run (`main.json`) and one line per fitted head (`runs_*.jsonl`).
- `results_v2x/`: the same for the extended penalty grid (Amendment V2-1).

No images, features or patient-level data are stored here.

## Running

```
FM=fmcib python src/train_heads.py     # and FM=ctfm
python src/analyze.py
GRIDX=x FM=fmcib python src/train_heads.py   # extended grid; create preds_v2x/ and results_v2x/ first
GRIDX=x python src/analyze.py
```

`LABELENC_ROOT` sets the working folder and `LABELENC_DATA` the folder of prepared inputs. The expected inputs are 64-voxel cubes at 1 mm, clipped to [-1000, 400] HU, with the file names used in `src/common.py` and `src/extract_features.py`. The code that prepares these cubes from the source images is not included.

## Data

All data are public:

- LIDC-IDRI, https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX
- National Lung Screening Trial, https://doi.org/10.7937/TCIA.HMQ8-J677
- LUNA25, https://doi.org/10.5281/zenodo.14223624 and https://doi.org/10.5281/zenodo.14673658
- NLST tumor annotations, https://doi.org/10.5281/zenodo.15643334, https://doi.org/10.5281/zenodo.17362624 and https://doi.org/10.7937/Y2DX-E334
- Navarra cohort, https://doi.org/10.5281/zenodo.21894313

The FMCIB weights and the CT-FM weights (`project-lighter/ct_fm_feature_extractor`) come from their authors' public releases.

## Requirements

Python 3 with PyTorch, MONAI, lighter-zoo, NumPy, pandas and scikit-learn.

## Contact

Corresponding author: Thanh-Nghia Nguyen, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), Vietnam.
