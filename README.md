# UMAG-Net

Reference implementation and result set for

> **UMAG-Net: An Uncertainty-Aware Multi-Scale Attention-Gated Network for Medical
> Image Segmentation and Downstream Clinical Diagnosis**

UMAG-Net couples a four-stage convolutional encoder with an Atrous Spatial
Pyramid Pooling bottleneck, a *Multi-scale Adaptive Uncertainty Module* (MAUM)
that produces a dense confidence map, and a confidence-guided skip fusion rule.
Stage 2 freezes the segmentation backbone and fits a linear probe on the pooled
bottleneck features for diagnostic classification.

This repository contains the code that produced every number in the manuscript,
the scripts that regenerate the tables and figures, the result files they read,
the training logs, and the held-out split manifest.

---

## Repository layout

```
code/
  segmentation/    benchmark, training/evaluation driver, ablation runner,
                   dataset preparation, significance tests
  clinical/        Stage-2 diagnostic pipeline (BUSI, ACDC)
  analyses/        the four reviewer-response experiments
                   (attention vs confidence, contrast strata, ensemble,
                    clustered bootstrap)
analysis/          scripts that rebuild the manuscript figures from results/
results/           per-seed and summary metrics, table sources, significance
                   tests, training logs, confidence statistics
manifests/         held-out split manifest with content hashes
docs/              reproducibility notes and model provenance
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` with CUDA is required for training; inference runs on CPU. Four entries
in the benchmark (`VMUNet`, `H-vmunet`, `MISSFormer`, `nnSAM`) import the authors'
repositories at run time, and `nnU-Net` requires `dynamic-network-architectures`:

```bash
pip install dynamic-network-architectures
git clone https://github.com/JCruan519/VM-UNet            # VMUNet
git clone https://github.com/wurenkai/H-vmunet            # H-vmunet
git clone https://github.com/sail-sg/MISSFormer           # MISSFormer
git clone https://github.com/ChaoningZhang/MobileSAM      # nnSAM encoder
export EXTERNAL_SEG_MODELS_ROOT=/path/to/those/repos
```

Without those checkouts the remaining thirteen entries still run; the benchmark
reports a clear error for the ones that are missing.

## Data

The four benchmarks are public and are **not** redistributed here:

| Dataset | Source |
|---|---|
| ACDC | Human Heart Project — https://humanheart-project.creatis.insa-lyon.fr/database/ |
| BUSI | Cairo University release — https://scholar.cu.edu.eg/?q=afahmy/pages/dataset |
| Kvasir-SEG | Simula Open Datasets — https://datasets.simula.no/kvasir-seg/ |
| LGG-MRI | TCIA, DOI 10.7937/K9/TCIA.2017.GJQ7R0EF |

Prepare them with the same pipeline that was used for the paper:

```bash
python code/segmentation/prepare_all.py --out /data/umag
export UMAG_DATASET_ROOT=/data/umag
```

The script de-duplicates image–mask pairs by content hash, asserts the pair count
against the published size of each release, partitions ACDC by patient and
LGG-MRI by subject (BUSI with class stratification), and writes a per-dataset
manifest recording split, subject identifier and content hash.

## Reproducing the paper

| Manuscript item | Command |
|---|---|
| Tables 4–7 (segmentation, 14 models) | `python code/segmentation/run_benchmark_v3.py --seg-script code/segmentation/umag_segmentation_benchmark.py --work-dir runs/bench --datasets ACDC BUSI Kvasir-SEG Lgg-mri --models ... --seeds 42 123 999` |
| Table 8 (significance) | `python code/segmentation/compute_significance.py --bench code/segmentation/umag_segmentation_benchmark.py --ckpt-dir runs/bench/ckpts --out runs/significance` |
| Table 9 (nine-configuration ablation) | `python code/segmentation/run_ablation_v3.py --seg-script code/segmentation/umag_segmentation_benchmark.py --work-dir runs/ablation --configs none attn aspp aspp_attn no_feedback const shuffled conf_only --seeds 42 123 999` |
| Table 10 (contrast strata) | `python code/analyses/exp2_contrast_stratification.py --bench ... --ckpt-dir ... --out runs/contrast` |
| Figures 7–9 (validation curves) | `python analysis/make_training_curves.py` (reads `results/training_logs.csv`) |
| Figure 10 (attention vs confidence) | `python code/analyses/exp1_attention_vs_confidence.py --figure` |
| Tables 12–13 (downstream) | `python code/clinical/clinical_acdc_patient.py` and the BUSI probe in `code/clinical/umag_clinical.py` |

`docs/REPRODUCIBILITY.md` lists the exact hyperparameters, the checkpoint naming
convention, and the mapping from every shipped CSV to the table it feeds.

## Notes

* All configurations of the ablation share the same topology and the same
  10.55M parameters; the disabled modules stay in the model and are simply not
  called. `UMAG_CONF_MODE` selects the confidence control used in the ablation
  (`full`, `no_feedback`, `const`, `shuffle`) and defaults to `full`.
* Inference-time replacement of the confidence map is **not** a valid ablation
  for this architecture: the decoder is trained with the map in the loop and
  collapses to an empty mask when it is replaced. The ablation trains each
  variant instead.
* Seeds 42/123/999 are used throughout. The training logs shipped in
  `results/training_logs.csv` are the source of Figures 7–9.

## License

MIT — see `LICENSE`. Third-party model code is not redistributed; each entry is
loaded from its authors' repository at run time.

## Citation

```bibtex
@article{umagnet2026,
  title   = {UMAG-Net: An Uncertainty-Aware Multi-Scale Attention-Gated Network
             for Medical Image Segmentation and Downstream Clinical Diagnosis},
  author  = {Shaaban, Mohamed Ali and Alsharkawy, Almohammady S. and Abdel Razek, Mohamed},
  journal = {Scientific Reports},
  year    = {2026}
}
```
