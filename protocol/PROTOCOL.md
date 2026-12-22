# Supplementary Protocol (version 2, with Amendment V2-1): encoding LIDC-IDRI malignancy ratings for converged linear heads on frozen CT foundation-model features

Written 2026-12-20, before any analysis in this protocol was run. The commit record is in protocol/HISTORY.md.

## History and transparency
- An earlier protocol (10/12/2026) and four amendments (10–11/12/2026) were run on one LIDC split, with AdamW heads as primary and converged L-BFGS heads added post hoc (amendment 4).
- Known results before this protocol: with converged heads on one split, no encoding of the ratings differed from E1 by more than 0.03 AUC on LUNA25; the CORN effect shrank to about −0.02; read-out effects were seen for E3, E5 and E6.
- Internal review of that analysis asked for converged heads throughout, repeated LIDC splits, a non-NLST test set and a simple clinical baseline. This protocol does that. It is therefore not blind to the direction of the results, and the paper will say so.
- FMCIB features are re-extracted with the published FMCIB intensity scaling. The scaling of the earlier features is not presented as a finding.

## Question
For linear heads fitted to convergence on frozen CT foundation-model features with LIDC-IDRI malignancy ratings, does the encoding of the ratings (in particular the handling of indeterminate score-3 nodules) change cancer discrimination on screening and non-screening cohorts with cancer outcomes? Does the answer depend on the foundation model and on how the head output is read?

## Data
- **Training:** the same 2,651 LIDC-IDRI nodules from 875 patients. No LIDC test set.
- **Repeated splits:** 20 patient-level splits (85% training, 15% validation), random seeds 0–19. Validation is used only to choose the L2 penalty.
- **T1 (primary):** LUNA25 public development set, 6,163 annotations, 555 malignant, 2,120 NLST participants.
- **T2 (secondary):** independent NLST set without LUNA25 participants, all sources and the LIDC-protocol subset.
- **T3 (secondary, external, non-NLST):** Navarra low-dose CT set (Zenodo 10.5281/zenodo.21894313), one nodule per case: 68 benign and 62 cancers with a mask (130 nodules), 64³ crops at 1 mm, centered on the largest mask component. The CT-to-blood interval and other clinical fields are not used.
- **Common representation:** 1 mm 64³ patches with HU clipped to [−1000, 400]. The Navarra crops are clipped the same way.
- No other data set is used.

## Foundation models (frozen)
- **FMCIB:** central 50³ mm crop, intensity (max(HU, −1024) + 1024)/3072 as in the published FMCIB preprocessing, 4096-d (src/extract_features.py).
- **CT-FM:** unchanged from the earlier protocol (512-d); Navarra features extracted with the same code.
- Features are z-scored with the training-part statistics of each split.

## Encodings (unchanged)
E1 exclude mean rating 2.5–3.5 (reference); E2 merge score 3 into benign; E3 three classes; E4 soft mean target; E5 reader distribution (KL); E6 ordinal CORN; E7 E1 with label smoothing 0.1.

## Heads (all converged)
- Linear head, float64, full-batch L-BFGS with strong-Wolfe line search and restarts, stopped at gradient max-norm < 1e-6 or 5,000 iterations; L2 penalty (λ/2)·‖W‖² on the weights.
- λ from 10^−5^ to 10^0^, chosen per split and encoding by the unpenalized validation loss of the encoding's own objective; the head is then refitted on the training part with that λ.
- Convergence is reported for every fit (iterations, final gradient norm). Fits that stop above 1e-5 are flagged.
- **Score of a nodule:** mean of the 20 split heads' scores (prespecified). The split-level AUCs are also reported.

## Read-outs
- **Primary read-out:** the default score of each encoding (E1, E2, E4, E7 sigmoid; E3 P(malignant); E5 expected rating; E6 expected CORN level).
- **Secondary read-outs (prespecified here, known from the earlier amendments):** E5 and E6 by P(rating 4 or 5); E3 by P(indeterminate or malignant).

## End points
- **Primary:** for each foundation model, the T1 nodule-level AUC difference E_j − E1 (j = 2…7) with patient-clustered bootstrap 95% CI (2,000 resamples).
- **Equivalence margin ±0.03 AUC:** a contrast is "within the margin" only if its whole 95% CI lies inside ±0.03. A CI that crosses a margin is "inconclusive"; a CI that excludes 0 but stays inside the margin is "a small difference within the margin".
- **Expectation (not blind, from the earlier analysis):** all primary contrasts within the margin for both models, E6 possibly below E1.
- **Secondary:**
  - the same contrasts on T2 (all, LIDC-protocol subset) and T3;
  - secondary read-outs, paired against the primary read-out of the same heads;
  - split-to-split variation: SD and range of the per-split AUC difference;
  - baseline: nodule diameter alone (T1 linked nodules, NLST reader diameter; T3 mask diameter), with paired score − diameter AUC differences;
  - calibration of E1 and the best and worst encodings on T1 and T3 (slope and calibration-in-the-large, logistic recalibration not refitted).
- Multiplicity: the 12 primary contrasts are reported with CIs only; no claim is based on a single secondary result.

## Not in scope
- No CNN trained from scratch, no fine-tuning, no LoRA, no input-size sweep, no augmented-feature probes, no comparison of foundation models with other model families.
- No head trained on cancer labels, no morphology-attribute supervision, no size-orthogonality, no subsolid framing, no rule-out thresholds, no counterfactuals.
- No claim about intensity scaling.

## Code and outputs
- src/extract_features.py → features_v2/{fmcib,ctfm}_{lidc,luna25,nlst,navarra}.npy
- src/train_heads.py → preds_v2/{fm}_split{s}.npz, results_v2/runs_{fm}.jsonl
- src/analyze.py → results_v2/main.json

## Amendment V2-1 (2026-12-20, written after the v2 results were known, before this analysis was run)
Finding that prompted it: the selected L2 penalty was at the upper end of the grid (λ = 1) in many fits (FMCIB: E1 15/20 splits, E6 18/20). The penalty choice may therefore be censored by the grid.
1. Sensitivity analysis: repeat the training with the grid extended to 10^−5^ to 10^2^ (same code, same splits). Outputs preds_v2x/, results_v2x/.
2. Report the share of fits at the grid edge in both runs, and the primary contrasts (T1, T3) of the extended run beside the protocol run.
3. The protocol run stays primary. If the extended run changes any verdict (within margin / inconclusive / outside margin), the paper says so in the Abstract.
Edited copy: file paths of the working repository and internal planning notes were removed, and scripts have their public names. No design item was changed. Dates and checksums of the originals are in HISTORY.md.
Version 2 and Amendment V2-1 were both written on 20 December 2026, each before its runs; HISTORY.md gives the commit times.
