# Multimodal Lung Cancer Subtype Classification

Bidirectional cross-modal fusion of CT scans and Whole Slide Images (WSI) for LUAD vs. LUSC classification using TCGA data.

## Overview

This project fuses two imaging modalities to classify lung cancer subtypes:

- **WSI (Whole Slide Images)** → patch tiling → UNI2 feature extraction (1536-dim)
- **CT scans** → DICOM→NIfTI conversion → SwinUNETR feature extraction (768-dim)
- **CrossModalFusion** → ABMIL aggregation + bidirectional cross-attention + Supervised Contrastive Loss

## Architecture

```
WSI patches (N × 1536)
       │
   ABMIL Attention          CT volume (768)
       │                         │
   WSI proj (512)           CT proj (512)
       │                         │
  Self-Attention           Self-Attention
       │                         │
   ┌───┴─────────────────────────┴───┐
   │   Bidirectional Cross-Attention  │
   │   WSI→CT   ←→   CT→WSI          │
   └───────────────┬─────────────────┘
                   │
             Concat + FFN (512)
                   │
             Classifier (2 classes)
                   │
            LUAD / LUSC
```

Loss: `CrossEntropy + λ × SupConLoss`

## Results

### Performance Metrics
![Clinical Metrics](figures/clinical_metrics.png)

### Confusion Matrix
![Confusion Matrix](figures/confusion_matrix_crossmodal.png)

### Ablation Study
![Ablation Chart](figures/ablation_chart.png)

### ABMIL Attention Heatmaps
Tissue regions weighted by the attention mechanism:

| | |
|---|---|
| ![](figures/heatmaps/TCGA-34-5232_abmil_heatmap.png) | ![](figures/heatmaps/TCGA-34-5241_abmil_heatmap.png) |
| ![](figures/heatmaps/TCGA-34-5928_abmil_heatmap.png) | ![](figures/heatmaps/TCGA-38-4625_abmil_heatmap.png) |
| ![](figures/heatmaps/TCGA-38-4626_abmil_heatmap.png) | ![](figures/heatmaps/TCGA-38-4628_abmil_heatmap.png) |

## Pipeline

```
1. wsi_tiling.py              — tile WSIs into patches
2. uni2_feature_extraction.py — extract UNI2 features from patches  (requires HF_TOKEN)
3. dicom_to_nifti.py          — convert CT DICOM series to NIfTI
4. swinunetr_feature_extraction.py — extract SwinUNETR features from CT
5. match_wsi_ct_patients.py   — pair patients across both modalities
6. train_loop.py              — train the CrossModalFusion model
7. ablation.py                — run ablation experiments
8. visualize_abmil.py         — generate ABMIL attention heatmaps
9. visualize_results.py       — plot metrics and confusion matrix
```

## Data

Requires access to [TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD) and [TCGA-LUSC](https://portal.gdc.cancer.gov/projects/TCGA-LUSC) from the GDC Data Portal.

- WSI downloads: use `gdc_manifest.py` to fetch the manifest
- CT downloads: via TCIA (The Cancer Imaging Archive)

Patient data, raw images, and extracted features are not included in this repository.

## Setup

```bash
pip install torch torchvision timm monai openslide-python h5py scikit-learn nibabel SimpleITK huggingface_hub tqdm pandas matplotlib seaborn
```

UNI2 model requires a HuggingFace token with access to [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h):

```bash
# Windows
set HF_TOKEN=hf_your_token_here

# Linux/macOS
export HF_TOKEN=hf_your_token_here
```

## Training

```bash
python train_loop.py
```

Key hyperparameters (in `train_loop.py`):
- `LR = 1e-4`, `EPOCHS = 40`, `PATIENCE = 8`
- `LAMBDA2 = 0.3` (contrastive loss weight)
- Class weights: `[19/8, 1.0]` (LUAD/LUSC imbalance)

## Model

| Component | Details |
|-----------|---------|
| WSI encoder | UNI2-h (ViT-H, 1536-dim) |
| CT encoder | SwinUNETR BTCV (768-dim) |
| Aggregation | ABMIL (Attention-Based MIL) |
| Fusion | Bidirectional Cross-Attention (8 heads, 2 layers) |
| Loss | CrossEntropy + SupConLoss (τ=0.07) |
