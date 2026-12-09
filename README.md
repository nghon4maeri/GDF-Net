# GDF-Net: Gated Residual Decoupling and Mask-Guided Feedback for Medical Image Segmentation

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Under%20Review-1B4F72.svg)](#7-citation)

Official PyTorch implementation of **"GDF-Net: Gated Residual Decoupling and Mask-Guided Feedback for Medical Image Segmentation"**.

**Authors:** **Ho-Nam Nguyen**<sup>1</sup> ([ORCID](https://orcid.org/0009-0006-1062-8098), `nhnam2428@clc.fitus.edu.vn`), **Minh Nhat Trinh**<sup>2</sup> (`ntminh@ualg.pt`), **Quan V. Dang**<sup>3</sup> (`quandv@fullstackdatascience.com`)

<sup>1</sup>Faculty of Information Technology, University of Science, Vietnam · <sup>2</sup>Quantitative Bio-imaging Lab, CCMAR/CIMAR-LA, Universidade do Algarve, Portugal · <sup>3</sup>FSDS Research Lab, Full Stack Data Science

![GDF-Net Architecture Overview](assets/fig1_gdfnet_architecture.png)

---

## Table of Contents

1. [Architecture & Mathematical Formulations](#1-architecture--mathematical-formulations)
2. [Main Results & Ablation Study](#2-main-results--ablation-study)
3. [Pretrained Weights](#3-pretrained-weights)
4. [Quick Start: Installation, Inference, Training & Evaluation](#4-quick-start-installation-inference-training--evaluation)
5. [Datasets: Descriptions, Deterministic Splits & Download Guide](#5-datasets-descriptions-deterministic-splits--download-guide)
6. [Repository Structure](#6-repository-structure)
7. [Citation](#7-citation)

---

## 1. Architecture & Mathematical Formulations

GDF-Net uses a hierarchical pure-convolutional **ConvFormer-S18** encoder ($\mathbf{E}_1$–$\mathbf{E}_4$ at strides $\{4,8,16,32\}$ with channels $\{64,128,320,512\}$) paired with a cascaded **MSCAM** decoder ($\mathbf{D}_4$–$\mathbf{D}_1$). Its primary architectural contribution lies in two skip-pathway modules (**MS-FDF** and **Mask-Guided LGAG**), complemented by training-free **Scale-Anchored Bi-ALT**, weight averaging (**Soup**), and optional knowledge distillation (**Distilled**) at deployment.

### 1.1 Multi-Scale Feature Decoupling Filter (MS-FDF)

![MS-FDF Block Diagram](assets/fig2_ms_fdf_module.png)

Across encoder stages $i \in \{1, 2, 3, 4\}$, MS-FDF refines each feature tensor $\mathbf{E}_i$ by subtracting a learned multi-scale structural core $\mathbf{x}_{\text{low}}$ from the raw feature map, isolating high-gradient edge/artifact residuals $\mathbf{x}_{\text{high}}$ for soft gating before residual fusion:

```math
\mathbf{L}_{\text{cat}} = \big[\text{DWConv}_{1\times 1}(\mathbf{E}_i) \;\Vert\; \text{DWConv}_{3\times 3}(\mathbf{E}_i) \;\Vert\; \text{DWConv}_{5\times 5}(\mathbf{E}_i)\big]
```

```math
\mathbf{x}_{\text{low}} = \text{ReLU}\!\left(\text{BN}\!\left(\text{Conv}_{1\times 1}(\mathbf{L}_{\text{cat}})\right)\right), \qquad
\mathbf{x}_{\text{high}} = \mathbf{E}_i - \mathbf{x}_{\text{low}}
```

```math
\boldsymbol{\beta} = \sigma\!\left(W_{\text{gate}}(\mathbf{x}_{\text{low}})\right), \qquad
\mathbf{x}_{\text{filt}} = \mathbf{x}_{\text{high}} \odot \boldsymbol{\beta}, \qquad
\tilde{\mathbf{E}}_i = \text{ReLU}\!\left(\text{BN}\!\left(\text{Conv}_{1\times 1}\!\left([\mathbf{x}_{\text{low}} \,\Vert\, \mathbf{x}_{\text{filt}}]\right)\right)\right) + \mathbf{E}_i
```

where $W_{\text{gate}}$ is a $\text{Conv}_{1\times 1} \to \text{BN} \to \text{ReLU} \to \text{DWConv}_{3\times 3} \to \text{BN} \to \text{ReLU} \to \text{Conv}_{1\times 1}$ bottleneck and $\sigma(\cdot)$ is the sigmoid function.

### 1.2 Mask-Guided Local-Global Attention Gate (Mask-Guided LGAG)

![Mask-Guided LGAG Block Diagram](assets/fig3_lgag_module.png)

For skip stages $i \in \{1, 2, 3\}$, Mask-Guided LGAG conditions dilated skip gating on both the upsampled decoder feature $\mathbf{D}_{i+1}$ and the upsampled auxiliary mask prior $\mathbf{M}_{i+1} = \sigma(\mathbf{Z}_{i+1})$ within a single forward pass:

```math
\mathbf{G} = \text{BN}\!\left(\text{Conv}_{1\times 1}\!\left(\text{Up}_{\times 2}(\mathbf{D}_{i+1})\right)\right), \qquad
\mathbf{F}_{\text{sg}} = \tilde{\mathbf{E}}_i + \mathbf{G}, \qquad
\mathbf{M}_{\text{up}} = \text{Up}_{\times 2}(\mathbf{M}_{i+1})
```

```math
\mathbf{X}_{\text{mid}} = \text{ReLU}\!\left(\text{BN}\!\left(\text{Conv}_{1\times 1}\!\left([\mathbf{F}_{\text{sg}} \,\Vert\, \mathbf{M}_{\text{up}}]\right)\right)\right), \qquad
\mathbf{K}_{\text{sum}} = \text{ReLU}\!\left(\text{BN}\!\left(\text{DWConv}_{3\times 3,\, d=1}(\mathbf{X}_{\text{mid}}) + \text{DWConv}_{3\times 3,\, d=2}(\mathbf{X}_{\text{mid}})\right)\right)
```

```math
\boldsymbol{\alpha} = \sigma\!\left(\text{BN}\!\left(\text{Conv}_{1\times 1}(\mathbf{K}_{\text{sum}})\right)\right), \qquad
\mathbf{S}_i = \text{ReLU}\!\left(\text{BN}\!\left(\text{Conv}_{3\times 3}\!\left(\tilde{\mathbf{E}}_i \odot \boldsymbol{\alpha}\right)\right)\right)
```

### 1.3 Scale-Anchored Bi-Parametric Adaptive Thresholding (Bi-ALT)

![Scale-Anchored Bi-ALT Block Diagram](assets/fig4_bi_alt_module.png)

Given the predicted probability map $\mathbf{P} = \sigma(\mathbf{Z}) \in [0, 1]^{H \times W}$ and a validation-calibrated base cutoff $T_{\text{base}}$, Bi-ALT anchors three probe thresholds and computes two image-level morphological statistics—the **Boundary Ambiguity Ratio** $\rho$ and the **Intermediate Foreground Fraction** $a_{\text{mid}}$:

```math
t_{\text{low}} = \text{clip}(T_{\text{base}} - 0.39,\; 0.25,\; 0.65), \qquad
t_{\text{mid}} = \text{clip}(T_{\text{base}} - 0.24,\; 0.35,\; 0.75), \qquad
t_{\text{high}} = \text{clip}(T_{\text{base}} + 0.01,\; 0.55,\; 0.93)
```

```math
\rho = \frac{A_{\text{low}}}{\max(A_{\text{high}},\; 1.0)}, \qquad
a_{\text{mid}} = \frac{A_{\text{mid}}}{H \cdot W}, \qquad
\text{where } A_c = \sum_{u,v} \mathbb{I}\!\left(\mathbf{P}(u,v) > t_c\right)
```

where $\mathbb{I}(\cdot)$ is the indicator function. Each image is then binarized via $\hat{\mathbf{Y}} = \mathbb{I}(\mathbf{P} \ge T_i)$ using the per-image threshold $T_i$:

```math
T_i =
\begin{cases}
\max(0.45,\; T_{\text{base}} - 0.18), & \text{if } \rho > 1.65 \text{ or } a_{\text{mid}} > 0.45 \quad (\text{diffuse / large lesion}) \\
\max(0.50,\; T_{\text{base}} - 0.06), & \text{else if } \rho > 1.32 \text{ or } a_{\text{mid}} > 0.28 \quad (\text{transitional}) \\
\min(0.94,\; T_{\text{base}}), & \text{otherwise} \quad (\text{crisp boundary})
\end{cases}
```

### 1.4 Model Variants Overview

All GDF-Net variants share the exact same **29.5M-parameter / 43.1-GFLOPs** architecture and differ only in weight inheritance and inference protocol:

| Variant | Weights / Inheritance | Additional Training | Inference | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Base** | $\theta_{\text{Base}}$ ($M_1$) | 300-ep base | 1-view, $\tau = 0.50$ | Core architecture |
| **Base + Bi-ALT** | $\theta_{\text{Base}}$ (from Base) | None (training-free) | 1-view, Bi-ALT | Adaptive cutoff |
| **Soup** | $0.70\,\theta_{\text{Base}} + 0.30\,\theta_{\text{Asym}}$ | $M_4$: 20-ep Focal-Tversky | 1-view, Bi-ALT | Weight averaging |
| **Distilled** | Init. from $\theta_{\text{Soup}}$ | 15-ep KD ($M_1$–$M_4$) | 1-view, Bi-ALT | Distilled student |
| **Ensemble** | $\theta_{\text{Soup}}$ (from Soup) | None beyond Soup | 8-view GeM, Bi-ALT | Multi-view ceiling |

---

## 2. Main Results & Ablation Study

All verified per-run summaries and paired significance test tables are stored in [`results/`](results/). Throughput is measured at batch size $1$ on an RTX 4060 Laptop GPU (forward-only: **31.3 FPS** at $384^2$ and **30.0 FPS** at $256^2$; end-to-end with Bi-ALT at $384^2$: **28.2 FPS**, excluding data loading).

### 2.1 ISIC-2018 Benchmark (Official 1,000-Image Test Split, $384 \times 384$)

| Model / Variant | Params | FPS (fwd) | Dice (%) | mIoU (%) | Recall (%) | Precision (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| EffNetV2-S (Detached Feedback) | 21.9M | 34.5 | 87.52 | 79.34 | **95.97** | 82.88 |
| ConvNeXtV2-Pico | **15.6M** | **38.2** | 87.55 | 80.12 | 95.31 | 84.10 |
| GDF-Netv2 (ConvNeXt-V2-T) | 32.3M | 29.8 | 89.35 | 82.18 | 95.01 | 86.46 |
| InceptionNeXt-Tiny | 28.1M | 32.8 | 89.38 | 82.12 | 94.36 | 87.17 |
| ConvNeXtV2-Nano | 21.6M | 33.4 | 89.64 | 82.63 | 94.88 | 87.12 |
| PVTv2-B2 (Same-Split) | 30.7M | 28.4 | 90.01 | 83.31 | 95.50 | 87.39 |
| **GDF-Net (Base)** | 29.5M | 31.3 | 90.17 | 83.32 | 94.55 | 88.38 |
| **GDF-Net (Base + Bi-ALT)** | 29.5M | 31.3 | 91.05 | 84.91 | 92.92 | 91.59 |
| **GDF-Net (Soup)** | 29.5M | 31.3 | 91.26 | 85.19 | 93.48 | 91.34 |
| **GDF-Net (Distilled)** `[Ref.]` | 29.5M | 31.3 | 91.27 | 85.16 | 93.85 | 90.95 |
| **GDF-Net (Ensemble)** | 29.5M | 3.8 | **91.46** | **85.54** | 93.30 | **91.88** |

### 2.2 Multi-Dataset & Zero-Shot Generalization

| Cohort / Transfer | Model / Variant | FPS (fwd) | Dice (%) | mIoU (%) |
| :--- | :--- | :---: | :---: | :---: |
| **CVC-ClinicDB** ($384^2, N=61$) | FANet-MFAD / GDF-Netv2 / PVTv2-B2 | 24.5 / 29.8 / 28.4 | 93.67 / 94.37 / 94.26 | 88.90 / 89.87 / 89.51 |
| | GDF-Net (Base / Soup / Distilled) | **31.3** | 92.49 / 93.95 / 93.97 | 87.57 / 88.99 / 89.10 |
| | **GDF-Net (Ensemble)** | 3.8 | **94.92** | **90.56** |
| **Kvasir-SEG** ($384^2, N=100$) | FANet-MFAD / GDF-Netv2 / PVTv2-B2 | 24.5 / 29.8 / 28.4 | 92.22 / 91.81 / 93.43 | 86.54 / 87.02 / 88.89 |
| | GDF-Net (Base / Soup / Ensemble) | **31.3** / **31.3** / 3.8 | 92.91 / 93.08 / 93.35 | 88.24 / 88.59 / 88.96 |
| | **GDF-Net (Distilled)** `[Ref.]` | **31.3** | **94.09** | **89.79** |
| **DSB-2018** ($256^2, N=67$) | GDF-Netv2 / PVTv2-B2 | 28.8 / 27.5 | 89.12 / 89.19 | 81.42 / 81.57 |
| | GDF-Net (Base / Soup / Ensemble) | **30.0** / **30.0** / 3.7 | 89.55 / 89.41 / 89.74 | 82.13 / 81.94 / 82.33 |
| | **GDF-Net (Distilled)** `[Ref.]` | **30.0** | **89.92** | **82.65** |
| **CVC $\to$ Kvasir** (Zero-Shot) | GDF-Netv2 / Base / **Ensemble** | 29.8 / **31.3** / 3.8 | 85.79 / 87.83 / **87.89** | 78.97 / **81.46** / 81.29 |
| **Kvasir $\to$ CVC** (Zero-Shot) | **GDF-Netv2** / Base / Ensemble | 29.8 / **31.3** / 3.8 | **87.83** / 78.72 / 80.71 | **80.52** / 72.79 / 74.97 |

### 2.3 300-Epoch Leave-One-Out Ablation Study (ISIC-2018, Single-View $\tau = 0.50$)

| Configuration | Params | GFLOPs | Dice (%) | mIoU (%) | Recall (%) | Precision (%) | HD95 (px) | ASD (px) | Low-IoU ($J<0.65$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (S18 + MSCAM) | 26.0M | 38.0 | 90.39 | 83.78 | 94.90 | 88.20 | 25.04 | 9.13 | **83** |
| 2. + MS-FDF | 28.2M | 40.0 | **90.64** | **84.31** | 94.83 | 88.87 | 24.10 | 8.85 | 88 |
| 3. + LGAG (feature only) | 27.3M | 41.1 | 89.30 | 82.33 | 96.07 | 85.73 | 26.52 | 10.25 | 103 |
| 4. + MS-FDF + LGAG (no mask) | 29.5M | 43.1 | 89.48 | 82.31 | **96.17** | 85.78 | 25.75 | 10.02 | 98 |
| 5. Mask-guided, `.detach()` | 29.5M | 43.1 | 90.09 | 83.40 | 92.03 | **90.84** | 22.99 | 9.16 | 92 |
| 6. Plain multi-scale control | 29.5M | 43.1 | 89.84 | 83.19 | 95.41 | 87.33 | 25.29 | 9.71 | 85 |
| 7. **GDF-Net (Base, full)** | 29.5M | 43.1 | 90.17 | 83.32 | 94.55 | 88.38 | **22.51** | **8.84** | **83** |

Full per-metric summaries and Holm-Bonferroni corrected paired $t$-test / Wilcoxon signed-rank results are in [`results/ablation_convformer_s18_configurations.csv`](results/ablation_convformer_s18_configurations.csv) and [`results/ablation_paired_tests_vs_m1.csv`](results/ablation_paired_tests_vs_m1.csv).

### 2.4 Qualitative Comparison & Feature Visualization

**Unbiased P75 Comparison against PVTv2-B2 across All Four Cohorts** (green: TP, red: FP, blue: FN, yellow: GT contour):

![Qualitative Comparison against PVTv2-B2 across Four Cohorts](assets/fig_qual_baseline_compare_4datasets.png)

**Mechanistic Feature Visualization (MS-FDF & Mask-Guided LGAG):**

![MS-FDF and Mask-Guided LGAG Feature Visualization](assets/fig_msfdf_lgag_visualization.png)

<details>
<summary><b>Click to expand per-dataset qualitative result samples (7 cohorts)</b></summary>

#### 1. ISIC-2018 (Dermoscopy)
![ISIC-2018 Result Sample](assets/result_sample_isic2018.png)

#### 2. CVC-ClinicDB (Colonoscopy)
![CVC-ClinicDB Result Sample](assets/result_sample_cvc_clinicdb.png)

#### 3. Kvasir-SEG (Gastrointestinal Endoscopy)
![Kvasir-SEG Result Sample](assets/result_sample_kvasir_seg.png)

#### 4. DSB-2018 (Cellular Microscopy Nuclei)
![DSB-2018 Result Sample](assets/result_sample_dsb2018.png)

#### 5. Extended Cohorts: ISBI-2012 EM-Dataset, CHASE-DB1 & DRIVE
![EM-Dataset Result Sample](assets/result_sample_em_dataset.png)
![CHASE-DB1 Result Sample](assets/result_sample_chasedb1.png)
![DRIVE Result Sample](assets/result_sample_drive.png)

</details>

---

## 3. Pretrained Weights

All released checkpoints are standard PyTorch `.pth` state dicts (`29,503,181` parameters, `534` keys). Download them via the Kaggle CLI and verify that each one loads into `GDFNet` with `strict=True`:

```bash
python scripts/download_weights.py --out-dir ./checkpoints --download-kaggle --verify
```

| Checkpoint | Dataset | Variant |
| :--- | :--- | :--- |
| `GDFNet_ISIC2018_Base_M1_ConvFormerS18_300ep_best.pth` | ISIC-2018 | Base ($M_1$ teacher) |
| `GDFNet_ISIC2018_Teacher_M2_LLRD_MultiScale_best.pth` | ISIC-2018 | $M_2$ multi-scale teacher |
| `GDFNet_ISIC2018_Soup_M1_M4_WiSE_best.pth` | ISIC-2018 | Weight soup ($0.70\,M_1 + 0.30\,M_4$) |
| `GDFNet_ISIC2018_RealTime_Distilled_Student_best.pth` | ISIC-2018 | Distilled student (single-pass) |
| `GDFNet_CVC_ClinicDB_ConvFormerS18_best.pth` | CVC-ClinicDB | Base |
| `GDFNet_Kvasir_SEG_ConvFormerS18_best.pth` | Kvasir-SEG | Base |
| `GDFNet_DSB2018_ConvFormerS18_best.pth` | DSB-2018 | Base |

See [`MIDL_REPRODUCIBILITY_CHECKLIST.md`](MIDL_REPRODUCIBILITY_CHECKLIST.md) for the full reproducibility checklist.

### 3.1 Leave-One-Out Ablation Checkpoints (ISIC-2018)

All six 300-epoch leave-one-out ablation checkpoints (`ConvFormer-S18` backbone, M1 training protocol, evaluated single-view at $\tau=0.50$ on the 1,000-image ISIC-2018 test split) are hosted in the public Kaggle dataset [`trnminh0108/gdfnet-isic2018-ablation-checkpoints`](https://www.kaggle.com/datasets/trnminh0108/gdfnet-isic2018-ablation-checkpoints):

```bash
kaggle datasets download -d trnminh0108/gdfnet-isic2018-ablation-checkpoints -p ./checkpoints/ablation --unzip
```

---

## 4. Quick Start: Installation, Inference, Training & Evaluation

### 4.1 Installation & Unit Tests

```bash
# Install pinned dependencies (or create Conda env via environment.yml)
pip install -r requirements.txt

# Run mathematical & architectural consistency unit tests (Eqs. 1-11 + 7 ablation configs)
pytest tests/test_mathematical_consistency.py -v
```

### 4.2 Minimal Single-Image Inference (PyTorch)

```python
import torch
from gdfnet import GDFNet, ScaleAnchoredBiALT

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GDFNet(pretrained=False).to(device).eval()

ckpt = torch.load("checkpoints/GDFNet_ISIC2018_Base_M1_ConvFormerS18_300ep_best.pth", map_location=device)
sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
model.load_state_dict(sd, strict=True)

# Input tensor: ImageNet-normalized RGB image [1, 3, 384, 384]
x = torch.randn(1, 3, 384, 384, device=device)
with torch.no_grad():
    prob = torch.sigmoid(model(x))[0, 0]  # [384, 384]

# Training-free Scale-Anchored Bi-ALT binarization (T_base = 0.74 for ISIC-2018)
bi_alt = ScaleAnchoredBiALT(t_base=0.74)
binary_mask = bi_alt.binarize(prob)       # uint8/bool binary mask [384, 384]
```

### 4.3 Training, Ablation & Benchmarking Commands

```bash
# 1. Download & verify pretrained checkpoints
python scripts/download_weights.py --out-dir ./checkpoints --download-kaggle --verify

# 2. Profile Fixed-Backbone (ConvFormer-S18) Leave-One-Out Ablation Complexity Matrix
python scripts/run_ablation_suite.py --mode profile

# 3. Train GDF-Net (Base) on ISIC-2018 with the M1 protocol (300 epochs, batch size 16)
python scripts/train_base.py \
  --train-img ./data/ISIC-2018/ISIC2018_Task1-2_Training_Input \
  --train-gt  ./data/ISIC-2018/ISIC2018_Task1_Training_GroundTruth \
  --val-img   ./data/ISIC-2018/ISIC2018_Task1-2_Validation_Input \
  --val-gt    ./data/ISIC-2018/ISIC2018_Task1_Validation_GroundTruth \
  --out-dir   ./checkpoints/base

# 4. Train a leave-one-out ablation configuration (cfg1_baseline .. cfg7_plain_ms)
python scripts/train_base.py \
  --train-img ./data/ISIC-2018/ISIC2018_Task1-2_Training_Input \
  --train-gt  ./data/ISIC-2018/ISIC2018_Task1_Training_GroundTruth \
  --val-img   ./data/ISIC-2018/ISIC2018_Task1-2_Validation_Input \
  --val-gt    ./data/ISIC-2018/ISIC2018_Task1_Validation_GroundTruth \
  --ablation  cfg1_baseline \
  --out-dir   ./checkpoints/cfg1

# 5. Run Statistical Significance Tests (Paired t-test, Wilcoxon, Holm-Bonferroni) & Benchmark Summaries
python scripts/run_statistical_tests.py
python scripts/evaluate_all_benchmarks.py

# 6. Profile Hardware Latency (ms), Throughput (FPS) & Peak VRAM
python scripts/profile_hardware.py --resolutions 256 384 512 768
```

---

## 5. Datasets: Descriptions, Deterministic Splits & Download Guide

### 5.1 Overview of Evaluated Datasets

| Dataset | Clinical Modality | Target | Total Scans | Train / Val / Test Split | Resolution | Key Clinical Challenges |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **ISIC-2018 (Task 1)** | Dermoscopy (RGB) | Skin Lesions | `3,694` | `2,594` / `100` / `1,000` (Official) | $384 \times 384$ | Hair occlusion, low contrast, optical vignetting, diffuse borders |
| **CVC-ClinicDB** | Colonoscopy (RGB) | Colorectal Polyps | `612` | `490` / `61` / `61` (`80/10/10`) | $384 \times 384$ | Specular mucosal glare, flat sessile margins (31 sequences) |
| **Kvasir-SEG** | GI Endoscopy (RGB) | GI Polyps | `1,000` | `800` / `100` / `100` (`80/10/10`) | $384 \times 384$ | Pedunculated polyp stalks, complex mucosal folds, variable scale |
| **DSB-2018** | Cellular Microscopy | Cell Nuclei ($\mathbf{Y} = \bigcup_k \mathbf{I}_k$) | `670` | `536` / `67` / `67` (`80/10/10`) | $256 \times 256$ | Clustered nuclei across brightfield, histopathology & fluorescence |
| **ISBI-2012 EM** | Electron Microscopy | Neuronal Membranes | `165` slices | `153` / `6` / `6` | $512 \times 512$ | Dense sub-pixel membrane filaments |
| **CHASE-DB1** | Retinal Fundus | Retinal Vessels | `28` | `20` / `4` / `4` | $768 \times 768$ | Thin 1–2 px capillary bifurcations |
| **DRIVE** | Retinal Fundus | Retinal Vessels | `20` | `12` / `2` / `6` | $576 \times 576$ | Low-contrast peripheral vessel branches |

### 5.2 How to Download All Datasets

#### Option A: Automated CLI Script (Recommended)

Configure your Kaggle API credentials (`~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables; never commit keys) and run [`scripts/download_datasets.py`](scripts/download_datasets.py):

```bash
# Download and prepare all datasets automatically
python scripts/download_datasets.py --data-root ./data --dataset all

# Or download a specific dataset:
python scripts/download_datasets.py --data-root ./data --dataset isic2018
python scripts/download_datasets.py --data-root ./data --dataset cvc_clinicdb
python scripts/download_datasets.py --data-root ./data --dataset kvasir_seg
python scripts/download_datasets.py --data-root ./data --dataset dsb2018
```

#### Option B: Direct Kaggle CLI / Official Archive Commands

```bash
# 1. ISIC-2018 Task 1 (Official Train/Test via Kaggle + Official 100-Image Validation via ISIC S3)
kaggle datasets download -d tschandl/isic2018-challenge-task1-data-segmentation -p ./data/ISIC-2018 --unzip
kaggle datasets download -d mfahimhossen/isic2018-test-groundtruth -p ./data/ISIC-2018 --unzip
wget https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip -P ./data/ISIC-2018
wget https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip -P ./data/ISIC-2018

# 2. CVC-ClinicDB
kaggle datasets download -d balraj98/cvcclinicdb -p ./data/CVC-ClinicDB --unzip

# 3. Kvasir-SEG
kaggle datasets download -d debeshjha1/kvasirseg -p ./data/Kvasir-SEG --unzip

# 4. DSB-2018
kaggle competitions download -c data-science-bowl-2018 -f stage1_train.zip -p ./data/DSB-2018

# 5. Extended Datasets (EM-Dataset, CHASE-DB1, DRIVE)
kaggle datasets download -d namnguynnnn/isbi2012-em-dataset -p ./data/EM-Dataset --unzip
kaggle datasets download -d khoongweihao/chasedb1 -p ./data/CHASE_DB1 --unzip
kaggle datasets download -d andrewmvd/drive-digital-retinal-images-for-vessel-extraction -p ./data/DRIVE --unzip
```

<details>
<summary><b>Click to expand representative dataset input samples (7 cohorts)</b></summary>

#### 1. ISIC-2018 (Dermoscopy Skin Lesion Segmentation)
![ISIC-2018 Dataset Sample](assets/dataset_sample_isic2018.png)

#### 2. CVC-ClinicDB (Colonoscopy Polyp Segmentation)
![CVC-ClinicDB Dataset Sample](assets/dataset_sample_cvc_clinicdb.png)

#### 3. Kvasir-SEG (Gastrointestinal Endoscopy Polyp Segmentation)
![Kvasir-SEG Dataset Sample](assets/dataset_sample_kvasir_seg.png)

#### 4. DSB-2018 (Cellular Microscopy Nuclei Segmentation)
![DSB-2018 Dataset Sample](assets/dataset_sample_dsb2018.png)

#### 5. Extended Cohorts: ISBI-2012 EM-Dataset, CHASE-DB1 & DRIVE
![EM-Dataset Sample](assets/dataset_sample_em_dataset.png)
![CHASE-DB1 Sample](assets/dataset_sample_chasedb1.png)
![DRIVE Sample](assets/dataset_sample_drive.png)

</details>

---

## 6. Repository Structure

```text
GDF-Net/
├── gdfnet/      # Core package: models, losses, inference (Bi-ALT, TTA, weight soup), data, metrics
├── scripts/     # Dataset/weight download, training, evaluation, ablation & profiling
├── configs/     # YAML hyperparameters for main runs and ablations
├── splits/      # Deterministic train/val/test split manifest
├── tests/       # Unit tests for the model equations & ablation variants
├── notebooks/   # Training & evaluation notebooks
├── results/     # Benchmark CSV summaries
└── assets/      # Figures used in this README
```

---

## 7. Citation

```bibtex
@misc{nguyen2026gdfnet,
  title  = {{GDF-Net}: Gated Residual Decoupling and Mask-Guided Feedback for Medical Image Segmentation},
  author = {Nguyen, Ho-Nam and Trinh, Minh Nhat and Dang, Quan V.},
  year   = {2026},
  note   = {Under review; code available at \url{https://github.com/nghon4maeri/GDF-Net}}
}
```
