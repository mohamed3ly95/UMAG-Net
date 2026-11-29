# Reproducibility notes

Everything below refers to the protocol used for the manuscript. All values are
produced by the scripts in `code/`, and the files in `results/` are the exact
inputs the manuscript tables were generated from.

## Training protocol

| Setting | Value |
|---|---|
| Input resolution | 256 × 256, single channel (RGB normalised for the natural-image entries) |
| Epochs | 20 for every model |
| Batch size | 8 (1 for MISSFormer, UniverSeg, SAM-Med2D, nnSAM) |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-5 |
| Schedule | learning rate × 0.5 after 50 epochs without validation-Dice improvement |
| Initialisation | He normal |
| Augmentation | horizontal flip, rotation, intensity variation — training split only |
| Model selection | best validation Dice |
| Seeds | 42, 123, 999 |
| Splits | 70/15/15; ACDC patient-level, LGG-MRI subject-level, BUSI class-stratified |
| Checkpoints | `{Dataset}_{Model}_seed{N}_best.pth` |

`UMAG_CONF_MODE` (see the benchmark header) selects the confidence control used
only in the ablation: `full` (default), `no_feedback`, `const`, `shuffle`.

## Manifest → table mapping

| Manuscript item | File in `results/` | Produced by |
|---|---|---|
| Tables 4–7 (Dice/IoU/HD95, 14 models × 4 datasets) | `segmentation_summary.csv`, `segmentation_per_seed.csv` | `run_benchmark_v3.py` |
| Table 8 (ΔDice, Bonferroni-adjusted p) | `significance_*.csv` | `compute_significance.py` |
| Table 9 (nine-configuration ablation) | `table9_source.csv` | `run_ablation_v3.py --assemble-only` |
| Table 10 (contrast strata, full model) | `contrast_strata.csv` | `exp2_contrast_stratification.py` |
| Table 11 (parameters, FLOPs, memory, latency) | `computational_comparison.csv` | `run_benchmark_v3.py` (computational sheet) |
| Tables 12–13 (BUSI / ACDC downstream) | `clinical_v2_results.csv` | `clinical/` |
| Figures 7–9 (validation curves) | `training_logs.csv` | `analysis/make_training_curves.py` |
| Figure 10 (attention vs confidence) | `attention_vs_confidence.csv` | `exp1_attention_vs_confidence.py` |
| §4.9 confidence–error statistics | `confidence_error.csv` | `analyse_confidence.py` |
| §4.9 ensemble comparison | `ensemble_vs_confidence.csv` | `exp3_ensemble_variance.py` |
| §4.9 non-collinearity statistics | `attention_vs_confidence.csv` (column `r_sp_C`) | `exp1_attention_vs_confidence.py` |

## Notes on two analyses

**Contrast strata.** `contrast_strata.csv` reports the full model only. A
stratified comparison against a model *trained* without the confidence map is
possible by running `exp2_contrast_stratification.py --no-patch` against the
ablation checkpoints (`const` / `shuffled`), but replacing the map at inference
time is not a valid ablation: the decoder is trained with the map in the loop and
collapses to an empty mask when it is replaced (Dice 0.925 → 0.000 on ACDC). This
is why the paper reports the aggregate ablation (Table 9) and the stratified
behaviour of the full model (Table 10) separately.

**Seeds.** The three training logs shipped in `results/training_logs.csv` are the
source of the curves. The manuscript reports mean ± standard deviation over the
three seeds everywhere.

## Held-out manifest

`manifests/test_split_manifest.csv` lists every held-out image and mask with its
MD5 digest (1,149 pairs: 294 ACDC, 116 BUSI, 150 Kvasir-SEG, 589 LGG-MRI). The
subject-level identifiers used for grouping are assigned by
`prepare_datasets_v3.py` from the raw directory structure and recorded in the
per-dataset manifest that the preparation script writes next to the dataset.
