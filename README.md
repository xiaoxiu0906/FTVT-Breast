# FTVT-Breast

Fine-Tuned Vision Transformers for molecular subtyping of breast cancer from dynamic
contrast-enhanced MRI (DCE-MRI).

This repository accompanies the manuscript:

> **A fine-tuned vision transformer approach for molecular subtyping of breast cancer with DCE-MRI: a comparative analysis**

The code reproduces a four-class classification study (Luminal A, Luminal B, HER2-positive,
triple-negative breast cancer) that benchmarks four frozen Vision Transformer (ViT)
backbones against seven CNN / hybrid architectures on a patient-level split of two public
cohorts (Duke Breast Cancer MRI and I-SPY2 / ACRIN-6698), and includes the ablation study,
the five-seed fixed-split reproducibility benchmark, the pairwise statistical-significance
analysis, and the computational-cost measurements reported in the paper.

---

## Overview

- **Task** — four-class molecular subtype classification from 2-D tumour-bearing DCE-MRI slices.
- **Models** — four Fine-Tuned Vision Transformer (FTVT) variants and seven comparison
  architectures, all with a shared task-specific classification head.
- **Evaluation** — patient-level stratified 70/30 split, 800 original training slices per
  subtype (1,600 after offline augmentation) and 400 test slices per subtype,
  macro-averaged precision / recall / F1, per-subtype metrics, and continuity-corrected
  McNemar tests with Holm correction.

---

## Repository layout

```
code/
├── GPU-complete/                 # Main reproducible pipeline (Python)
│   ├── pipeline.py               # Unified entry point for all paper stages
│   ├── run.py                    # Train / evaluate FTVT experiments (cv, holdout, ablation)
│   ├── models.py                 # 4 FTVTs, 7 comparators, and ablation head variants
│   ├── evaluation.py             # Metrics, McNemar test, patient-clustered confidence intervals
│   ├── statistics_from_oof.py    # Rebuild five-fold results + McNemar comparison family
│   ├── preprocess.py             # Build a traceable patient-level dataset from raw volumes
│   ├── preprocess_holdout.py     # Export the paper's 3,200 training + 1,600 test slices
│   ├── augment_holdout.py        # One offline augmentation per original training slice
│   ├── benchmark.py              # Parameter / MACs / latency benchmarking (Table 10)
│   ├── figures.py                # Confusion matrices, curves, ROC, occlusion/XAI figures
├── holdout-rerun/                # Five-seed fixed-split reproducibility scripts
│   ├── run_ftvt_confirmatory.py        # Repeat the 4 FTVTs across seeds (42–46)
│   ├── run_reproducibility_all11.py    # Repeat all 11 architectures across seeds
│   └── evaluate_repeat_tta.py          # Horizontal-flip (test-time) inference comparison
├── going_modular/
│   └── engine.py                 # Original train_step / test_step / train loop (notebook era)
├── FTVT.ipynb                    # Original FTVT training notebook
└── DeepLearning Models.ipynb     # Original baseline-model notebook
```

---

## Requirements

- Python 3.9+
- PyTorch 2.6+ and Torchvision 0.21+ (CUDA build recommended; the AMP protocols require CUDA)
- `timm` (for the Swin-T backbone)
- `numpy`, `pandas`, `scipy`, `scikit-learn`
- `Pillow`, `matplotlib`, `tqdm`
- `nibabel` (raw DICOM / NIfTI preprocessing)
- `fvcore` (MAC counting)
- `openpyxl` (cohort label spreadsheets)

The reported experiments were run with PyTorch 2.6.0, Torchvision 0.21.0 and scikit-learn
1.3.0 on an NVIDIA RTX 4060 (8 GB) with an Intel Core i7-14700HX and 32 GB RAM.

---

## Models

Four FTVT variants (frozen ImageNet-pretrained ViT + trainable custom head):

| Key | Model | Patch | Encoder layers | Hidden dim |
|---|---|---|---|---|
| `vit_b_16` | FTVT-B/16 | 16×16 | 12 | 768 |
| `vit_b_32` | FTVT-B/32 | 32×32 | 12 | 768 |
| `vit_l_16` | FTVT-L/16 | 16×16 | 24 | 1024 |
| `vit_l_32` | FTVT-L/32 | 32×32 | 24 | 1024 |

Seven comparison architectures: `resnet50`, `efficientnet_b0`, `mobilenet_v2`,
`densenet121`, `swin_t`, `convnext_base`, and `hybrid` (EffNetV2-S + four-block
Transformer encoder).

The custom classification head is
`BatchNorm1d → Linear(width, 512) → ReLU → Dropout(0.5) → Linear(512, 256) → ReLU → Dropout(0.5) → Linear(256, 4)`.
Ablation variants replace it with `linear`, `no_bn`, or `no_dropout`, and two backbone
strategies (`last3`, `full`) unfreeze parts of the encoder.

---

## Data preparation

The workspace must be a directory that contains an `FTVTBreast/` folder (the study data) and
the two raw cohort folders used for preprocessing (`DukeDataset` and `ISPY2Dataset`).


```bash
# Build the fixed patient-level hold-out dataset (3200 train + 1600 test original slices)
python pipeline.py raw1 --workspace /path/to/workspace --output /path/to/out


# Train the 11 architectures on the fixed hold-out split
python pipeline.py paper-holdout --workspace /path/to/workspace --output /path/to/out \
    --manifest /path/to/manifest.csv

# Five-fold patient-level cross-validation
python pipeline.py paper-cv --workspace /path/to/workspace --output /path/to/out \
    --manifest /path/to/manifest.csv --folds /path/to/patient_cv5_folds.csv

# Rebuild the five-fold CV mean ± SD and the McNemar comparison table from out-of-fold predictions
python pipeline.py statistics --output /path/to/out/patient_cv

# FTVT-L/16 ablation study (head variants + backbone freezing strategies)
python pipeline.py paper-ablation --workspace /path/to/workspace --output /path/to/out \
    --manifest /path/to/manifest.csv

# Parameters / MACs / latency benchmark (Table 10)
python pipeline.py benchmark --output /path/to/out

# Export figures (confusion matrices, training curves, ROC, occlusion/XAI)
python pipeline.py paper-figures --workspace /path/to/workspace --output /path/to/out \
    --manifest /path/to/manifest.csv
```

Useful flags: `--seed 42` (default), `--epochs 32`, `--batch 16`, `--lr 1e-4`,
`--backbone-lr 1e-5`, `--fp32` (disable AMP), `--random-init` (disable ImageNet weights),
`--smoke` (tiny real-data run), and `--models` to restrict a single run to a model subset.

---

## Five-seed fixed-split reproducibility

The `holdout-rerun/` scripts reproduce the five-seed (42–46) fixed-split benchmark on the
`BreastData` folders:

```bash
cd code/holdout-rerun

# Four FTVT variants, seeds 42–46
python run_ftvt_confirmatory.py --data /path/to/BreastData --output /path/to/out

# All 11 architectures, seeds 42–46 (mean ± SD summary, paper Table 9)
python run_reproducibility_all11.py --data /path/to/BreastData --output /path/to/out

# Horizontal-flip (test-time) inference from the trained checkpoints
python evaluate_repeat_tta.py --data /path/to/BreastData --source /path/to/out --output /path/to/tta-out
```

Each run stores per-seed `predictions.csv`, `subtypes.csv`, `confusion.npy` and `metrics.json`,
and `summarize()` aggregates mean ± standard deviation across seeds.

---

## Statistical significance

Pairwise significance against FTVT-L/16 is computed with the **continuity-corrected
McNemar test** and corrected for ten comparisons with the **Holm procedure**
(`evaluation.pairwise` / `statistics_from_oof.py`). For each comparison it reports the two
discordant counts, the paired accuracy difference in percentage points, and the raw and
Holm-adjusted p-values, reproducing Table 11.

---

## Original notebooks

`FTVT.ipynb` and `DeepLearning Models.ipynb` are the original single-seed notebooks used to
produce the initial results; `going_modular/engine.py` contains the `train_step` / `test_step`
/ `train` loop they share. The `GPU-complete/` scripts supersede them with an auditable,
config-locked implementation of the same protocol.
